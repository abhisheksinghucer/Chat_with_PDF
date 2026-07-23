from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from chains.rag_chain import llm

multi_query_prompt = ChatPromptTemplate.from_template(
"""
You are an expert search assistant.

Generate FOUR different search queries that could retrieve
relevant information from a technical document.

Rules:
- Do NOT answer the question.
- Each query should be on a new line.
- Keep each query short.
- Preserve the original meaning.
- Return ONLY the queries.

Question:
{question}
"""
)

multi_query_chain = (
    multi_query_prompt
    | llm
    | StrOutputParser()
)