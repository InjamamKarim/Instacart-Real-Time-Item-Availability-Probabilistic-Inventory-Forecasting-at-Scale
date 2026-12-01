"""CLI entry point to run the full G-T-R Probabilistic Inventory Forecasting pipeline."""

from src.pipeline import run_full_pipeline


def main() -> None:
    results = run_full_pipeline()
    print("=== G-T-R Pipeline Complete ===")
    print("\n--- Evaluation Hierarchy (Brier / ECE / PR-AUC) ---")
    print(results["eval_df"].to_string(index=False))
    print("\n--- Online A/B Simulation ---")
    print(results["ab_df"].to_string(index=False))
    print("\n--- Monitoring Contract ---")
    print(results["alerts_df"].to_string(index=False))
    print("\n--- Serving & Stability Summary ---")
    print("Serving:", results["manifest"]["serving_cost_report"])
    print("SHAP Stability:", results["manifest"]["streaming_shap_stability"])
    print("xains Faithfulness Mean:", results["manifest"]["xains_faithfulness_mean"])


if __name__ == "__main__":
    main()
