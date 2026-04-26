import torch
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt

# Завантаження pretrained моделі
model = models.resnet50(pretrained=True)
model.eval()

# Трансформації (підготовка зображення)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Класи ImageNet
import json
import urllib.request

url = "https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json"
class_idx = json.load(urllib.request.urlopen(url))
idx2label = [class_idx[str(k)][1] for k in range(len(class_idx))]


def classify_image(img_path):
    # Завантаження
    img = Image.open(img_path).convert('RGB')

    # Підготовка
    input_tensor = transform(img)
    input_batch = input_tensor.unsqueeze(0)

    # Передбачення
    with torch.no_grad():
        output = model(input_batch)

    # Ймовірності
    probabilities = torch.nn.functional.softmax(output[0], dim=0)

    # Топ-3
    top3 = torch.topk(probabilities, 3)

    print(f"\nРезультати для {img_path}:")
    results = []
    for i in range(3):
        label = idx2label[top3.indices[i]]
        prob = top3.values[i].item()
        results.append(f"{label} ({prob:.2f})")
        print(f"{i+1}. {label}: {prob:.4f}")

    # Відображення
    plt.imshow(img)
    plt.title("\n".join(results))
    plt.axis("off")
    plt.show()


# Список зображень
images = ['cat.jpg', 'dog.jpg', 'car.jpg']

for img in images:
    classify_image(img)