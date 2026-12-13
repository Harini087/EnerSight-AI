
import json
import os
from datetime import datetime

DATABASE_FILE = os.path.join(
    os.path.dirname(__file__),
    "database",
    "energy_data.json"
)


def load_energy_data():

    if not os.path.exists(DATABASE_FILE):
        return []

    try:
        with open(DATABASE_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, list):
            return []

        return data

    except (json.JSONDecodeError, OSError):
        return []


def save_energy_data(data):

    if not isinstance(data, list):
        raise ValueError("Energy data must be a list.")

    os.makedirs(
        os.path.dirname(DATABASE_FILE),
        exist_ok=True
    )

    with open(DATABASE_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)

    # Verify saved records
    saved_data = load_energy_data()

    if len(saved_data) != len(data):
        raise IOError("Energy records could not be verified.")

    return True
