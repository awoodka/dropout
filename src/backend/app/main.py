from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routers.experiments import router as experiments_router


def create_app() -> FastAPI:
    app = FastAPI(title="ML Model Dashboard API", version="1.0.0")

    # CORS for local dev
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(experiments_router, prefix="/api")
    return app


app = create_app()


