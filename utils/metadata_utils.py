import json
import os
from datetime import datetime

METADATA_FILE = "metadata/index_metadata.json"


def save_metadata(metadata):

    os.makedirs("metadata", exist_ok=True)

    with open(METADATA_FILE, "w") as file:
        json.dump(metadata, file, indent=4)


def load_metadata():

    if not os.path.exists(METADATA_FILE):
        return []

    try:
        with open(METADATA_FILE, "r") as file:
            return json.load(file)
    except json.JSONDecodeError:
        return []

def create_metadata(
    file_name,
    file_hash,
    embedding_model,
    chunk_count
):

    return {
        "file_name": file_name,
        "file_hash": file_hash,
        "embedding_model": embedding_model,
        "chunk_count": chunk_count,
        "indexed_at": datetime.now().isoformat()
    }

def get_metadata_by_filename(file_name):

    metadata = load_metadata()

    for document in metadata:

        if document["file_name"] == file_name:
            return document

    return None