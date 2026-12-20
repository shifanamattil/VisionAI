import requests

url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"

response = requests.get(url)

with open("assets/car.jpg", "wb") as file:
    file.write(response.content)

print("Image downloaded successfully!")