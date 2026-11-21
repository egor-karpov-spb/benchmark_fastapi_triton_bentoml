from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from common.ort_model import ResNet18


class InferenceRequest(BaseModel):
    input: list


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = ResNet18()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/readyz")
def readiness():
    return {"ready": True}


@app.post("/infer")
def infer(payload: InferenceRequest, request: Request) -> list[list[float]]:
    try:
        return request.app.state.model.predict_one(payload.input).tolist()
    except (ValueError, TypeError, OverflowError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
