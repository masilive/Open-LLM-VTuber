import httpx
from loguru import logger

from .translate_interface import TranslateInterface, TranslationError

REQUEST_TIMEOUT_SECONDS = 10.0


class DeepLXTranslate(TranslateInterface):
    api_endpoint: str = "http://127.0.0.1:1188/v2/translate"
    target_lang: str = "JP"

    def __init__(self, api_endpoint: str, target_lang: str):
        self.api_endpoint = api_endpoint
        self.target_lang = target_lang
        self._client = httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS)

    # translate v2 endpoint from DeepLX
    def translate(self, text: str) -> str:
        """Translate text through a DeepLX server.

        Args:
            text: Text to translate.

        Returns:
            The translated text.

        Raises:
            TranslationError: If the server cannot be reached or returns an
                unusable response.
        """
        try:
            response = self._client.post(
                self.api_endpoint,
                json={"text": [text], "target_lang": self.target_lang},
            )
            response.raise_for_status()
            translations = response.json()["translations"]
            return " ".join(item["text"] for item in translations)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            logger.error(f"DeepLX translation failed: {type(exc).__name__}: {exc}")
            raise TranslationError(f"DeepLX translation failed: {exc}") from exc
