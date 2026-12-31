from typing import Literal

from pydantic import BaseModel, Field, ValidationError , model_validator

class AnalystAnswer(BaseModel):
    """Final answer to the user's question about the music store data."""

    answerable: bool = Field(
        description="True if the database could answer the question. False if it's out of scope, "
                    "the data is restricted or missing, or the question is unclear."
    )
    sql: str | None = Field(
        description="The final SQL query whose result the answer is based on. Null if no query was run."
    )
    assumptions: list[str] = Field(
        description="Interpretations you made, e.g. 'revenue = SUM(Invoice.Total)'. Empty list if none."
    )
    answer: str = Field(
        description="Direct answer in 1-3 sentences, using the actual numbers from the query results. "
                    "If the question is unclear, ask the user what they mean."
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="high = query answered it exactly; medium = needed assumptions; low = partial or uncertain."
    )

    @model_validator(mode="after")
    def enforce_confidence_rules(self):
        # Code enforces what the description only asks for
        if not self.answerable:
            self.confidence = "low"            # no real answer means no confidence
        elif self.assumptions and self.confidence == "high":
            self.confidence = "medium"         # any assumption means the answer isn't exact
        return self

def fallback_answer(text: str) -> AnalystAnswer:
    """Used when the agent stops early (blocked input, call limit, step limit)."""
    return AnalystAnswer(
        answerable=False, sql=None, assumptions=[], answer=text, confidence="low"
    )


# if __name__ == "__main__":
#     import json

#     # 1. The JSON schema the LLM receives
#     print(json.dumps(AnalystAnswer.model_json_schema(), indent=2))

#     # 2. A valid object
#     ok = AnalystAnswer(
#         answerable=True,
#         sql="SELECT BillingCountry, SUM(Total) AS sales FROM Invoice GROUP BY 1 ORDER BY 2 DESC LIMIT 1",
#         assumptions=["Revenue = SUM(Invoice.Total)"],
#         answer="USA spent the most, with 523.06 in total sales.",
#         confidence="high",
#     )
#     print(ok.model_dump_json(indent=2))

#     # 3. Validation catches bad data
#     try:
#         AnalystAnswer(answerable=True, sql=None, assumptions=[], answer="x", confidence="very high")
#     except ValidationError as e:
#         print("\nValidation error:\n", e)

# from agent.llm import get_llm
# from agent.schemas import AnalystAnswer

# llm = get_llm().with_structured_output(AnalystAnswer)
# r = llm.invoke("What's the weather in Paris?")
# print(type(r).__name__)   # AnalystAnswer, not AIMessage
# print(r.answerable, r.confidence)
# print(r.answer)
