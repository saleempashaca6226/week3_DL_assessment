
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Create FastAPI application
app = FastAPI(title="News Category Prediction API")

# Load the saved model and tokenizer
MODEL_PATH = Path(__file__).resolve().parent / "saved_distilbert_news"

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_PATH))

model.eval()

# Category names in the correct label order
labels = [
    "comp.graphics",
    "rec.sport.hockey",
    "sci.space",
    "talk.politics.misc"
]

# Input format
class TextRequest(BaseModel):
    text: str

# Prediction endpoint
@app.post("/predict")
def predict(request: TextRequest):

    # Reject empty or whitespace-only text
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Text cannot be empty")

    # Tokenize input
    inputs = tokenizer(
        request.text,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )

    # Predict
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

        confidence, predicted_class = torch.max(probabilities, dim=1)

    # Get predicted category
    predicted_label = labels[predicted_class.item()]

    return {
        "label": predicted_label,
        "confidence": round(confidence.item(), 4)
    }
