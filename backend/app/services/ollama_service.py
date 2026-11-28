
import httpx

from app.core.config import settings


class OllamaService:

    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL.rstrip("/")

    async def check_connection(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(
                    f"{self.base_url}/api/tags"
                )
                return response.status_code == 200

        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[dict]:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    f"{self.base_url}/api/tags"
                )
                response.raise_for_status()

                data = response.json()

                return [
                    {
                        "name": model.get("name", "unknown"),
                        "size": model.get("size")
                    }
                    for model in data.get("models", [])
                ]

        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Could not retrieve Ollama models: {exc}"
            ) from exc

    async def generate(
        self,
        prompt: str,
        model: str,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 512
    ) -> str:

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }

        if system_prompt:
            payload["system"] = system_prompt

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(180.0)
            ) as client:

                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json=payload
                )

                response.raise_for_status()

                data = response.json()

                result = data.get("response", "").strip()

                if not result:
                    raise RuntimeError(
                        "Ollama returned an empty response."
                    )

                return result

        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama returned HTTP {exc.response.status_code}: "
                f"{exc.response.text[:500]}"
            ) from exc

        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Ollama generation failed: {exc}"
            ) from exc


ollama_service = OllamaService()