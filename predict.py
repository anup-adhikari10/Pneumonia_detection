import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import sys
import os


def predict_image(image_path, model_path='best_pneumonia_model.pth'):
    if not os.path.exists(image_path):
        print(f" Error: Could not find image at '{image_path}'")
        return

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    class_names = ['Lung_Opacity', 'Normal', 'Viral Pneumonia']

    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features

    model.fc = nn.Linear(num_ftrs, len(class_names))

    try:
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    except FileNotFoundError:
        print(f" Error: Could not find model weights at '{model_path}'. Did you run train.py first?")
        return

    model = model.to(device)
    model.eval()

    try:
        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image)
        input_batch = input_tensor.unsqueeze(0).to(device)
    except Exception as e:
        print(f" Error loading image: {e}")
        return

    with torch.no_grad():
        outputs = model(input_batch)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        _, predicted_idx = torch.max(outputs, 1)

        predicted_class = class_names[predicted_idx.item()]
        confidence = probabilities[predicted_idx.item()].item() * 100

    print("\n" + "=" * 45)
    print("🩺 AI RADIOLOGIST - DIAGNOSIS REPORT")
    print("=" * 45)
    print(f"File Analysed:  {os.path.basename(image_path)}")

    if predicted_class == "Normal":
        print(f"Diagnosis:      ✅ {predicted_class}")
    else:
        print(f"Diagnosis:      ⚠️ {predicted_class}")

    print(f"Confidence:     {confidence:.2f}%")
    print("=" * 45 + "\n")


if __name__ == '__main__':
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        img_path = input("Enter the path to the X-ray image you want to test:\n> ")

    predict_image(img_path)