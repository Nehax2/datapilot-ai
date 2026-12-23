from typing import Literal

from pydantic import BaseModel, Field, ConfigDict, model_validator


class MissingValueConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    column: str = Field(min_length=1)

    strategy: Literal[
        "mean",
        "median",
        "mode",
        "constant",
        "drop"
    ]

    fill_value: str | int | float | bool | None = None

    @model_validator(mode="after")
    def validate_fill_value(self):
        if self.strategy == "constant" and self.fill_value is None:
            raise ValueError(
                "A fill value is required for constant strategy."
            )

        return self


class TextStandardizationConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    column: str = Field(min_length=1)

    strategy: Literal[
        "lower",
        "upper",
        "title",
        "strip",
        "normalize_spaces",
        "standardize"
    ]


class CleaningConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    missing_values: list[MissingValueConfig] = Field(
        default_factory=list
    )

    text_standardization: list[TextStandardizationConfig] = Field(
        default_factory=list
    )

    remove_duplicates: bool = False

    duplicate_strategy: Literal[
        "first",
        "last",
        "none"
    ] = "first"

    duplicate_columns: list[str] | None = None