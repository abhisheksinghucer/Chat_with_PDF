import os
from utils.hash_utils import calculate_file_hash
from utils.metadata_utils import get_metadata_by_filename

DATA_FOLDER = "data"


def get_pdf_files():

    pdf_files = []

    for file in os.listdir(DATA_FOLDER):

        if file.endswith(".pdf"):

            pdf_files.append(
                os.path.join(DATA_FOLDER, file)
            )

    return pdf_files

def needs_indexing(pdf_path):

    file_name = os.path.basename(pdf_path)

    current_hash = calculate_file_hash(pdf_path)

    metadata = get_metadata_by_filename(file_name)

    if metadata is None:
        return True

    return metadata["file_hash"] != current_hash