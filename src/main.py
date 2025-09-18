import asyncio
import json
import logging
from datetime import datetime

import pandas as pd
from agents import BaseAgent
from config import env
from config import logger
from evaluator import Evaluator
from interfaces import TestCase
from langchain_huggingface import HuggingFaceEmbeddings
from providers import BaseProvider
from providers import OpenRouterProvider
from vector_retrievers import BaseVectorRetriever
from vector_retrievers import PineconeVectorRetriever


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

        result["model_name"] = env.OPENROUTER_MODEL_NAME
        result["embedding_model"] = "sentence-transformers/all-MiniLM-L6-v2"
        result["vector_store"] = "Pinecone"
        result["evaluation_timestamp"] = datetime.now().isoformat()
        result["user_input_length"] = len(row["user_input"])
        result["expected_output_length"] = len(row["expected_output"])

        results.append(result)

    results_df = pd.DataFrame(results)

    metric_columns = [col for col in results_df.columns if col in choosen_metrics]

    for metric in metric_columns:
        if metric in results_df.columns:
            results_df[f"{metric}_percentile"] = results_df[metric].rank(pct=True) * 100

    if metric_columns:
        results_df["average_score"] = results_df[metric_columns].mean(axis=1)
        results_df["min_score"] = results_df[metric_columns].min(axis=1)
        results_df["max_score"] = results_df[metric_columns].max(axis=1)

    summary_stats = {
        "total_test_cases": len(results_df),
        "successful_evaluations": len(
            results_df[results_df["context_precision"].notna()]
        ),
        "average_context_precision": results_df["context_precision"].mean(),
        "average_context_recall": results_df["context_recall"].mean(),
        "average_response_relevancy": results_df["response_relevancy"].mean(),
        "average_faithfulness": results_df["faithfulness"].mean(),
        "evaluation_date": datetime.now().isoformat(),
        "model_used": env.OPENROUTER_MODEL_NAME,
    }

    results_df.to_csv(RESULTS_DATASET, index=False)
    logging.info(f"Scores saved to {RESULTS_DATASET}")

    summary_file = RESULTS_DATASET.replace(".csv", "_summary.json")
    with open(summary_file, "w") as f:
        json.dump(summary_stats, f, indent=2)

    logging.info(f"Summary saved to {summary_file}")


if __name__ == "__main__":
    asyncio.run(start_evaluation_from_csv(TEST_CASES_DATASET))
