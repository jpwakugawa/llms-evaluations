from config import logger
from embeddings.pinecone import PineconeEmbedding
from embeddings.base import BaseEmbedding
from evaluators.base import BaseEvaluator
from evaluators.maritalk import MaritalkEvaluator
from evaluators.aws import AWSEvaluator
from evaluators.openrouter import OpenRouterEvaluator

import asyncio
import logging
import pandas as pd
from typing import Hashable
from datetime import datetime


RESULTS_DATASET = (
    f"datasets/evaluated_scores/{datetime.now().strftime('%Y%m%d-%H-%M-%S')}.csv"
)
TEST_CASES_DATASET = "datasets/test_cases.csv"
TOP_K = 5

logger.setup_logging()


async def evaluate_contexts(
    evaluator: BaseEvaluator,
    user_input: str,
    expected_output: str,
    retrieved_contexts: list[str],
    prefix: str,
    df: pd.DataFrame,
    idx: Hashable,
):
    try:
        context_precision = await evaluator.get_context_precision(
            user_input, expected_output, retrieved_contexts
        )
        context_recall = await evaluator.get_context_recall(
            user_input, expected_output, retrieved_contexts
        )
        df.at[idx, f"context_precision w/ {prefix}"] = context_precision
        df.at[idx, f"context_recall w/ {prefix}"] = context_recall

        top_context = retrieved_contexts[0] if retrieved_contexts else ""
        df.at[idx, f"top_context w/ {prefix}"] = top_context

        logging.info(
            f"[{prefix}] Row {idx}: Precision={context_precision}, Recall={context_recall}, TopContext={top_context[:50]}"
        )
    except Exception as e:
        logging.error(f"Error processing row {idx} with {prefix}: {e}")
        df.at[idx, f"context_precision w/ {prefix}"] = e
        df.at[idx, f"context_recall w/ {prefix}"] = e
        df.at[idx, f"top_context w/ {prefix}"] = e


async def start_evaluation_from_csv(csv_path: str):
    df = pd.read_csv(csv_path)

    evaluator: BaseEvaluator = OpenRouterEvaluator()
    embedding: BaseEmbedding = PineconeEmbedding()

    for idx, row in df.iterrows():
        user_input = row["user_input"]
        expected_output = row["expected_output"]

        logging.info(f"Processing row {idx}: {user_input}")
        # Simple search
        simple_retrieved_contexts = embedding.search_text(user_input, top_k=TOP_K)
        await evaluate_contexts(
            evaluator,
            user_input,
            expected_output,
            simple_retrieved_contexts,
            "simple",
            df,
            idx,
        )

        # Similarity search
        similarity_retrieved_contexts = embedding.similarity_search(user_input, k=TOP_K)
        await evaluate_contexts(
            evaluator,
            user_input,
            expected_output,
            similarity_retrieved_contexts,
            "similarity",
            df,
            idx,
        )

    result_cols = ["id"] + [
        col
        for col in df.columns
        if col.startswith("context_") or col.startswith("top_context")
    ]
    results_df = df[result_cols]
    results_df.to_csv(RESULTS_DATASET, index=False)
    logging.info(f"Scores saved to {RESULTS_DATASET}")


if __name__ == "__main__":
    asyncio.run(start_evaluation_from_csv(TEST_CASES_DATASET))
