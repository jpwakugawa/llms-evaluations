from evaluator import Evaluator
from vector_retrievers import PineconeVectorRetriever, BaseVectorRetriever
from providers import OpenRouterProvider, BaseProvider
from agents import BaseAgent

from config import logger, env
from interfaces import TestCase

from langchain_huggingface import HuggingFaceEmbeddings
import pandas as pd
import asyncio
import logging
from datetime import datetime


RESULTS_DATASET = (
    f"datasets/evaluated_scores/{datetime.now().strftime('%Y%m%d-%H-%M-%S')}.csv"
)
TEST_CASES_DATASET = "datasets/test_cases.csv"
TOP_K = 5

logger.setup_logging()


async def start_evaluation_from_csv(csv_path: str):
    df = pd.read_csv(csv_path)
    choosen_metrics = env.RAGAS_METRICS.split(",") if env.RAGAS_METRICS else []

    provider: BaseProvider = OpenRouterProvider()
    vector_retriever: BaseVectorRetriever = PineconeVectorRetriever()
    agent = BaseAgent()

    evaluator = Evaluator(
        llm=provider.get_llm(),
        embedding_llm=HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        ),
        vector_retriever=vector_retriever,
        base_agent=agent,
    )

    results = []
    for idx, row in df.iterrows():
        test_case = TestCase(
            id=row["id"],
            user_input=row["user_input"],
            expected_output=row["expected_output"],
        )
        result = await evaluator.run(
            methods=choosen_metrics,
            test_case=test_case,
        )
        results.append(result)

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_DATASET, index=False)
    logging.info(f"Scores saved to {RESULTS_DATASET}")


if __name__ == "__main__":
    asyncio.run(start_evaluation_from_csv(TEST_CASES_DATASET))
