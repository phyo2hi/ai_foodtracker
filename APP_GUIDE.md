# Food Tracker app

The app lets you upload a photo, review the suggested food, enter its edible weight, and see estimated nutrients. You can also choose a food manually.

## Run locally

Open PowerShell in the `food_tracker` folder. Create and activate a virtual environment, then install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open http://127.0.0.1:8000 in your browser. Keep PowerShell open while using the app. Press Ctrl+C to stop it.

If PowerShell blocks environment activation, use `.\.venv\Scripts\python.exe` with the pip and uvicorn commands from the project folder instead.

## How it works

- `static/` contains the HTML, CSS and JavaScript interface.
- `app.py` serves the interface, loads `food_resnet18.pth` on the first photo request, and calculates nutrients for the entered weight.
- `train_food_classifier.py` trains the existing ResNet classifier using `dataset/train` and `dataset/val`.

The current app supports banana and egg. The classifier assumes the photo contains one of its trained classes, so it can give confident suggestions for other foods. Always review the suggested food. The model does not measure portion weight. The egg reference is for whole raw egg without shell, and the banana reference excludes the peel. Cooking and added ingredients can change the values.

Nutrition values are based on USDA SR Legacy reference entries for [raw bananas](https://www.ars.usda.gov/ARSUserFiles/80400525/Data/SR27/reports/sr27fg09.pdf#page=146) and [whole raw egg](https://www.ars.usda.gov/ARSUserFiles/80400525/Data/SR/SR28/reports/sr28fg01.pdf#page=402). Values are scaled from 100 g of edible food.

## Add foods later

Add matching class folders to the training and validation datasets and retrain with `python train_food_classifier.py --data-dir dataset`. Add corresponding entries to `FOODS` in `app.py` and nutrient labels and units in `static/app.js`. Class folder names must match the food IDs.
