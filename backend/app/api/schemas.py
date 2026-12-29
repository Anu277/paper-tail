from pydantic import BaseModel, Field

# Every research question costs ~12+ LLM calls against a shared, rate-limited
# key and is interpolated into 5 prompts — unbounded input is both a cost and
# a prompt-stuffing lever. 2000 chars is far above any real question.
MAX_QUESTION_CHARS = 2000


class ResearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class ClaimResponse(BaseModel):
    text: str
    paper_id: str


class ResearchResponse(BaseModel):
    question: str
    final_report: str
    claims: list[ClaimResponse]
    claims_by_paper: dict[str, list[str]]
    search_history: list[str]
    iterations: int
    decision: str


class CorpusPaper(BaseModel):
    paper_id: str
    title: str
    published: str
    search_query: str | None


class CorpusResponse(BaseModel):
    papers: list[CorpusPaper]


class CorpusBuildRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=200)
    # 200 = the frontend's own <input max>; each paper means a download, a GROBID
    # parse and embedding, and the pipeline reprocesses the whole corpus every run.
    count: int = Field(ge=1, le=200)
