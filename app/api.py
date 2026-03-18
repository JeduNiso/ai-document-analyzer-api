from fastapi import APIRouter, UploadFile, File, HTTPException
from openai import AuthenticationError, RateLimitError, APIStatusError
from app.services.ai_service import analyze_text
from app.models.schemas import TextRequest

router = APIRouter()


@router.post("/analyze")
async def analyze_document(file: UploadFile = File(...)):
    content = await file.read()
    text = content.decode("utf-8")
    try:
        result = analyze_text(text)
        return {"result": result}
    except RateLimitError:
        raise HTTPException(status_code=429, detail="OpenAI quota exceeded. Check billing/quota.")
    except AuthenticationError:
        raise HTTPException(status_code=401, detail="Invalid OpenAI API key.")
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"OpenAI API error: {exc.status_code}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/analyze-json")
async def analyze_json(request: TextRequest):
    try:
        result = analyze_text(request.text)
        return {"result": result}
    except RateLimitError:
        raise HTTPException(status_code=429, detail="OpenAI quota exceeded. Check billing/quota.")
    except AuthenticationError:
        raise HTTPException(status_code=401, detail="Invalid OpenAI API key.")
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"OpenAI API error: {exc.status_code}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
