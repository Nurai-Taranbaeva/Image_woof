import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File, HTTPException
from torchvision import transforms
from PIL import Image
from io import BytesIO
import uvicorn

classes = [
    'Australian_terrier',
    'Border_terrier',
    'English_foxhound',
    'Old_English_sheepdog',
    'Rhodesian_ridgeback',
    'Samoyed',
    'Shih-Tzu',
    'beagle',
    'dingo',
    'golden_retriever'
]


class ImageCNN(nn.Module):
    def __init__(self, num_classes):
        super(ImageCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Linear(64 * 28 * 28, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


app = FastAPI(title="ImageScene AI")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ImageCNN(num_classes=10)

model.load_state_dict(
    torch.load(
        "model (23).pth",
        map_location=device,
        weights_only=True
    )
)

model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


@app.get("/")
def home():
    return {"message": "ImageScene AI is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid image format"
        )

    try:
        image = Image.open(
            BytesIO(await file.read())
        ).convert("RGB")

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Cannot read image"
        )

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted = torch.max(probabilities, 1)

    return {
        "class_name": classes[predicted.item()],
        "confidence": round(confidence.item() * 100, 2)
    }


if __name__ == "__main__":
    uvicorn.run(app,host="127.0.0.1",port=8001)