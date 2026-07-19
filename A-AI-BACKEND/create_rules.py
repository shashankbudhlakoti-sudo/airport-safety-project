"""
Camera_02 aur Camera_03 ke liye Attendance rule create karta hai
(same config jo Camera_01 ki rule mein hai).

Requires: pip install requests
Run: python create_rules.py
"""

import requests

BASE_URL = "http://localhost:8000/api/v1"  # <-- apna backend host:port confirm kar lo

# Same condition as the existing Camera_01 rule
RULE_CONDITION = {
    "type": "attendance",
    "data": {
        "role": "admin",
        "entryTimeStart": "08:00",
        "entryTimeEnd": "20:00",
        "exitTime": "20:00",
        "intervalCheck": True,
    },
}

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

TARGET_CAMERA_NAMES = ["Bosch_Camera_02", "Bosch_Camera_03"]


def get_cameras():
    resp = requests.get(f"{BASE_URL}/cameras/")
    resp.raise_for_status()
    return resp.json()


def create_rule(camera_id, camera_name):
    payload = {
        "name": f"Admin Attendance - {camera_name}",
        "event": "attendance",
        "condition": RULE_CONDITION,
        "enabled": True,
        "cameraId": camera_id,
        "cameraName": camera_name,
        "days": DAYS,
    }
    resp = requests.post(f"{BASE_URL}/rules/", json=payload)
    print(f"\n>>> Creating rule for {camera_name} (id={camera_id})")
    print("Status:", resp.status_code)
    try:
        print("Response:", resp.json())
    except Exception:
        print("Raw:", resp.text)
    return resp


if __name__ == "__main__":
    cameras = get_cameras()
    name_to_id = {cam["name"]: cam.get("id") for cam in cameras}

    for name in TARGET_CAMERA_NAMES:
        cam_id = name_to_id.get(name)
        if not cam_id:
            print(f"⚠️  Camera '{name}' not found in /cameras/ response - skipping")
            continue
        create_rule(cam_id, name)