import pandas as pd

from backend.app.services.data_quality_service import assess_data_quality

from backend.app.services.eda_service import (
    analyze_numerical_columns
)

from backend.app.services.categorical_service import (
    analyze_categorical_columns
)

from backend.app.services.correlation_service import (
    analyze_correlations
)

from backend.app.services.distribution_service import (
    analyze_distributions
)

from backend.app.services.insight_service import (
    generate_quality_insights,
    generate_numerical_insights
)

from backend.app.services.categorical_insight_service import (
    generate_categorical_insights
)

from backend.app.services.correlation_insight_service import (
    generate_correlation_insights
)


def run_eda_pipeline(
    df: pd.DataFrame,
    bins: int = 10,
    correlation_threshold: float = 0.7
) -> dict:
    """Run the complete exploratory data analysis pipeline."""

    if df.empty:
        raise ValueError("The dataset is empty.")

    if not 0 <= correlation_threshold <= 0.95:
        raise ValueError(
            "Correlation threshold must be between 0 and 0.95."
        )

    # Step 1: Dataset overview
    quality = assess_data_quality(df)
    dataset_overview = {
        key: quality[key]
        for key in ("total_rows", "total_columns", "missing_values", "duplicate_rows")
    }

    # Step 2: Numerical analysis
    numerical_analysis = analyze_numerical_columns(df)

    # Step 3: Categorical analysis
    categorical_analysis = analyze_categorical_columns(df)

    dataset_overview["numerical_columns"] = len(numerical_analysis)
    dataset_overview["categorical_columns"] = len(categorical_analysis)

    # Step 4: Correlation analysis
    correlation_analysis = analyze_correlations(
        df,
        threshold=correlation_threshold
    )

    # Step 5: Distribution analysis
    distribution_analysis = analyze_distributions(
        df,
        bins=bins
    )

    # Step 6: Generate statistical insights
    quality_insights = generate_quality_insights(df, result=quality)

    numerical_insights = generate_numerical_insights(df, result=numerical_analysis)

    categorical_insights = generate_categorical_insights(df, result=categorical_analysis)

    correlation_insights = generate_correlation_insights(
        df,
        correlation_threshold=correlation_threshold,
        result=correlation_analysis
    )

    # Step 7: Combine all insights
    all_insights = (
        quality_insights
        + numerical_insights
        + categorical_insights
        + correlation_insights
    )

    # Step 8: Count insights by severity
    insight_summary = {
        "total_insights": len(all_insights),

        "warnings": sum(
            1 for item in all_insights
            if item["severity"] == "warning"
        ),

        "information": sum(
            1 for item in all_insights
            if item["severity"] == "info"
        ),

        "success": sum(
            1 for item in all_insights
            if item["severity"] == "success"
        )
    }

    # Step 9: Return combined results
    return {
        "dataset_overview": dataset_overview,

        "numerical_analysis": numerical_analysis,

        "categorical_analysis": categorical_analysis,

        "correlation_analysis": correlation_analysis,

        "distribution_analysis": distribution_analysis,

        "insight_summary": insight_summary,

        "insights": {
            "data_quality": quality_insights,
            "numerical": numerical_insights,
            "categorical": categorical_insights,
            "correlation": correlation_insights
        }
    }
