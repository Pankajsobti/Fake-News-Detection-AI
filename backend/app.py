from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from model_utils import predict_news

app = FastAPI()

# Enable frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request body structure
class NewsRequest(BaseModel):
    text: str

# Home route
@app.get("/")
def home():
    return {
        "message": "Fake News Detection API Running"
    }

# Prediction route
@app.post("/predict")
def predict(request: NewsRequest):

    result = predict_news(request.text)

    return result