import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from app.config import get_settings
from app.controller.chat_controller import router as chat_router
from app.controller.document_controller import router as document_router
from app.controller.health_controller import router as health_router
from app.controller.rag_controller import router as rag_router
from app.database.init_db import init_db
from app.database.session import dispose_engine
from app.dependencies import close_container

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("app").setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    await init_db()
    yield
    await close_container()
    await dispose_engine()


settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(health_router)
app.include_router(document_router)
app.include_router(chat_router)
app.include_router(rag_router)
