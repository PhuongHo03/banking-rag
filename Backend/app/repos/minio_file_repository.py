from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from io import BytesIO
from typing import Any

from minio import Minio


class MinioFileRepository:
    def __init__(
        self,
        *,
        endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        secure: bool,
    ) -> None:
        self.bucket = bucket
        self.client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
        )

    async def put_object(self, object_name: str, content: bytes, content_type: str) -> None:
        await asyncio.to_thread(self._put_object_sync, object_name, content, content_type)

    async def delete_object(self, object_name: str) -> None:
        await asyncio.to_thread(self.client.remove_object, self.bucket, object_name)

    async def stat_object(self, object_name: str) -> Any:
        return await asyncio.to_thread(self.client.stat_object, self.bucket, object_name)

    async def stream_object(self, object_name: str) -> AsyncIterator[bytes]:
        response = await asyncio.to_thread(self.client.get_object, self.bucket, object_name)
        try:
            while True:
                chunk = await asyncio.to_thread(response.read, 64 * 1024)
                if not chunk:
                    break
                yield chunk
        finally:
            await asyncio.to_thread(response.close)
            await asyncio.to_thread(response.release_conn)

    def _put_object_sync(self, object_name: str, content: bytes, content_type: str) -> None:
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)
        self.client.put_object(
            self.bucket,
            object_name,
            BytesIO(content),
            length=len(content),
            content_type=content_type,
        )
