"""Serve the food photo app and portion based nutrition estimates."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Food Tracker")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

# USDA SR Legacy values per 100 g of edible portion. See README for sources.
FOODS = {
    "banana": {
        "name": "Banana (raw)",
        "nutrients": {"calories": 89, "carbs": 22.8, "protein": 1.09,
                      "fat": 0.33, "fiber": 2.6, "potassium": 358,
                      "vitamin_c": 8.7, "vitamin_b6": 0.367, "magnesium": 27},
    },
    "egg": {
        "name": "Egg (whole, raw)",
        "nutrients": {"calories": 143, "carbs": 0.72, "protein": 12.6,
                      "fat": 9.51, "fiber": 0, "potassium": 138,
                      "vitamin_c": 0, "vitamin_d": 2, "iron": 1.75,
                      "calcium": 56, "choline": 293.8},
    },
}


@lru_cache(maxsize=1)
def load_classifier():
    import torch
    from torch import nn
    from torchvision import models, transforms

    checkpoint = torch.load(ROOT / "food_resnet18.pth", map_location="cpu", weights_only=True)
    classes = checkpoint["class_names"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return model, classes, transform


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/foods")
def list_foods():
    return [{"id": key, "name": food["name"]} for key, food in FOODS.items()]


@app.post("/api/predict")
def predict(photo: UploadFile = File(...)):
    import torch

    data = photo.file.read(10 * 1024 * 1024 + 1)
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "Photo must be 10 MB or smaller.")
    try:
        with Image.open(BytesIO(data)) as source:
            photo_image = source.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Please choose a valid image.") from None
    try:
        model, classes, transform = load_classifier()
    except (OSError, KeyError, RuntimeError, ValueError) as exc:
        raise HTTPException(503, "Could not load the food model. Check the checkpoint and dependencies.") from exc
    with torch.inference_mode():
        probabilities = model(transform(photo_image).unsqueeze(0)).softmax(dim=1)[0]
    index = int(probabilities.argmax())
    label = classes[index]
    return {"label": label, "food_id": label if label in FOODS else None,
            "confidence": round(float(probabilities[index]), 4)}


@app.get("/api/nutrition/{food_id}")
def nutrition(food_id: str, grams: float = Query(100, gt=0, le=5000)):
    if food_id not in FOODS:
        raise HTTPException(404, "Food not found.")
    food = FOODS[food_id]
    return {"food_id": food_id, "name": food["name"], "grams": grams,
            "nutrients": {key: round(value * grams / 100, 3)
                          for key, value in food["nutrients"].items()}}
