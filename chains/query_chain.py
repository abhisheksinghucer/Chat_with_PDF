from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from chains.rag_chain import llm

query_prompt = ChatPromptTemplate.from_template(
"""
You are an expert search assistant.

Rewrite the user's question into a concise search query that
would retrieve the best information from a technical document.

Rules:
- Do NOT answer the question.
- Return ONLY the improved search query.
- Keep it short.
- Preserve the original meaning.

Question:
{question}
"""
)

query_chain = (
    query_prompt
    | llm
    | StrOutputParser()
)