from app.database.session import engine
from app.orm import models  # noqa: F401 - registers ORM models with Base
from app.orm.base import Base


async def init_db() -> None:
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
