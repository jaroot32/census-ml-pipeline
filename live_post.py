import requests

url = "https://census-ml-pipeline.onrender.com/predict"

data = {
    "age": 39,
    "workclass": "State-gov",
    "fnlgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

response = requests.post(url, json=data, timeout=90)

print(f"Request: POST {url}")
print(f"Status code: {response.status_code}")
print(f"Result: {response.json()}")
