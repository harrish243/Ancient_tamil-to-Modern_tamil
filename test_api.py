import requests

url = "http://localhost:8000/translate"
files = {"file": open("images_categorised/0/0.jpeg", "rb")}

try:
    response = requests.post(url, files=files)
    print("Status Code:", response.status_code)
    print("Response:", response.json())
except Exception as e:
    print("Error:", e)
