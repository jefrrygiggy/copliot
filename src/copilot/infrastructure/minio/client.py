import io

from minio import Minio

from copilot.config import settings


class MinioClient:
    """MinIO storage client with lazy initialization."""

    def __init__(self) -> None:
        self._client: Minio | None = None

    @property
    def client(self) -> Minio:
        if self._client is None:
            self._client = Minio(
                settings.MINIO_ENDPOINT,
                access_key=settings.MINIO_ACCESS_KEY,
                secret_key=settings.MINIO_SECRET_KEY,
                secure=settings.MINIO_SECURE,
            )
            self._ensure_bucket()
        return self._client

    def _ensure_bucket(self) -> None:
        if not self._client.bucket_exists(settings.MINIO_BUCKET):
            self._client.make_bucket(settings.MINIO_BUCKET)

    async def upload(self, object_key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        self.client.put_object(
            settings.MINIO_BUCKET,
            object_key,
            io.BytesIO(data),
            length=len(data),
            content_type=content_type,
        )
        return object_key

    async def download(self, object_key: str) -> bytes:
        response = self.client.get_object(settings.MINIO_BUCKET, object_key)
        data = response.read()
        response.close()
        response.release_conn()
        return data

    async def delete(self, object_key: str) -> None:
        self.client.remove_object(settings.MINIO_BUCKET, object_key)


minio_client = MinioClient()
