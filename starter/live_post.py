"""Send a POST request to the deployed Census API."""

import requests


URL = "https://census-mlops-fastapi.onrender.com/predict"

data = {
    "age": 37,
    "workclass": "Private",
    "fnlgt": 284582,
    "education": "Masters",
    "education-num": 14,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 50,
    "native-country": "United-States",
}

response = requests.post(
    URL,
    json=data,
    timeout=120,
)

print("Inference result:", response.json())
print("Status code:", response.status_code)