"""Run the whole pipeline: (generate sample data if none) -> clean -> EDA -> SQL -> segments -> model -> business case."""
from src import analyze, business, clean, config, generate_sample_data, model, segment, sql_analysis


def run():
    if not config.RAW_PATH.exists():
        generate_sample_data.main()
    for step in (clean, analyze, sql_analysis, segment, model, business):
        print(f"\n=== {step.__name__.split('.')[-1]} ===")
        step.main()


if __name__ == "__main__":
    run()
