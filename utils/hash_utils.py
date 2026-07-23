import hashlib
import os

HASH_FILE = "metadata/pdf_hash.txt"

def calculate_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        while chunk := file.read(4096):
            sha256.update(chunk)

    return sha256.hexdigest()

def save_hash(hash_value):

    os.makedirs("metadata", exist_ok=True)

    with open(HASH_FILE, "w") as file:
        file.write(hash_value)

def load_hash():

    if not os.path.exists(HASH_FILE):
        return None

    with open(HASH_FILE, "r") as file:
        return file.read()