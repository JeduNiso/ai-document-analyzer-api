from dotenv import load_dotenv
from fastapi import FastAPI
from app.api import router

load_dotenv()
app = FastAPI(title="AI Document Analyzer API")

app.include_router(router)

@app.get("/")
def root():
    return {"message": "AI Document Analyzer is running"}
