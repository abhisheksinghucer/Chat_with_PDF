from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

def split_documents(documents):

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):

        chunk.metadata["chunk"] = index

        chunk.metadata["source"] = os.path.basename(
            chunk.metadata["source"]
        )

    for chunk in chunks[:3]:
        print(chunk.metadata)
    return chunks