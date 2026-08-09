import json


def save_vector_store(vector_store, file_path):
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(vector_store, file)


def load_vector_store(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)
