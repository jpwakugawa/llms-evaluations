from evaluator import Evaluator
from config import logger

import asyncio
import logging
import pandas as pd


RESULTS_DATASET = "datasets/evaluated_scores.csv"
TEST_CASES_DATASET = "datasets/test_cases.csv"

logger.setup_logging()


async def start_evaluation_from_csv(csv_path: str):
    df = pd.read_csv(csv_path)

    evaluator = Evaluator()

    for idx, row in df.iterrows():
        try:
            user_input = row["user_input"]
            expected_output = row["expected_output"]

            context_precision = await evaluator.get_context_precision(
                user_input, expected_output
            )
            context_recall = await evaluator.get_context_recall(
                user_input, expected_output
            )
            df.at[idx, "context_precision"] = context_precision
            df.at[idx, "context_recall"] = context_recall
            logging.info(
                f"Processed row {idx}/{len(df)}: Precision={context_precision}, Recall={context_recall}"
            )
        except Exception as e:
            logging.error(f"Error processing row {idx}: {e}")
            df.at[idx, "context_precision"] = "error"
            df.at[idx, "context_recall"] = "error"
            continue

    results_df = df[["id", "context_precision", "context_recall"]]
    results_df.to_csv(RESULTS_DATASET, index=False)
    logging.info(f"Scores saved to {RESULTS_DATASET}")


if __name__ == "__main__":
    asyncio.run(start_evaluation_from_csv(TEST_CASES_DATASET))
