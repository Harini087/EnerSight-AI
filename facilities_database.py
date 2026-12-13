
import json
import os
import uuid
from datetime import datetime

DATABASE_FILE = os.path.join(
    os.path.dirname(__file__),
    "database",
    "facilities.json"
)


def load_facilities():
    os.makedirs(os.path.dirname(DATABASE_FILE), exist_ok=True)

    if not os.path.exists(DATABASE_FILE):
        default_facility = {
            "facility_id": str(uuid.uuid4()),
            "name": "Main Facility",
            "facility_type": "Factory",
            "location": "Not specified",
            "created_at": datetime.now().isoformat()
        }

        save_facilities([default_facility])
        return [default_facility]

    try:
        with open(DATABASE_FILE, "r", encoding="utf-8") as file:
            facilities = json.load(file)

        if isinstance(facilities, list):
            return facilities

        return []

    except (json.JSONDecodeError, OSError):
        return []


def save_facilities(facilities):
    os.makedirs(os.path.dirname(DATABASE_FILE), exist_ok=True)

    temporary_file = DATABASE_FILE + ".tmp"

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(facilities, file, indent=4)

    os.replace(temporary_file, DATABASE_FILE)


def add_facility(name, facility_type, location):
    name = name.strip()
    location = location.strip()

    if not name:
        raise ValueError("Facility name is required.")

    if not location:
        raise ValueError("Facility location is required.")

    facilities = load_facilities()

    for facility in facilities:
        if facility.get("name", "").strip().casefold() == name.casefold():
            raise ValueError("This facility already exists.")

    new_facility = {
        "facility_id": str(uuid.uuid4()),
        "name": name,
        "facility_type": facility_type,
        "location": location,
        "created_at": datetime.now().isoformat()
    }

    facilities.append(new_facility)
    save_facilities(facilities)

    return new_facility
