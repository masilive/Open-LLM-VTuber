import atexit
import threading

import requests
from loguru import logger
from .openai_compatible_llm import AsyncLLM

# Loading a model can take minutes on a slow machine; unloading is quick.
_PRELOAD_TIMEOUT = (5, 300)
_UNLOAD_TIMEOUT = (5, 30)

# Models that already have an unload hook registered for interpreter exit.
_exit_unloads: set[tuple[str, str]] = set()


def _chat_url(base_url: str) -> str:
    """Return Ollama's native chat endpoint for an OpenAI-compatible base URL."""
    return base_url.rstrip("/").removesuffix("/v1") + "/api/chat"


def _unload_model(base_url: str, model: str) -> None:
    """Ask Ollama to drop a model from memory."""
    logger.info(f"Ollama: Unloading model: {model}")
    try:
        # unloading is just the same as preload, but with keep alive set to 0
        logger.debug(
            requests.post(
                _chat_url(base_url),
                json={"model": model, "keep_alive": 0},
                timeout=_UNLOAD_TIMEOUT,
            )
        )
    except requests.exceptions.RequestException as e:
        logger.warning(f"Failed to unload model {model}: {e}")


class OllamaLLM(AsyncLLM):
    def __init__(
        self,
        model: str,
        base_url: str,
        llm_api_key: str = "z",
        organization_id: str = "z",
        project_id: str = "z",
        temperature: float = 1.0,
        keep_alive: float = -1,
        unload_at_exit: bool = True,
    ):
        self.keep_alive = keep_alive
        self.unload_at_exit = unload_at_exit
        self.cleaned = False
        super().__init__(
            model=model,
            base_url=base_url,
            llm_api_key=llm_api_key,
            organization_id=organization_id,
            project_id=project_id,
            temperature=temperature,
        )
        # The server is warmed up in the background: this constructor runs on
        # the event loop, and loading a model would freeze every client.
        self._preload_thread = threading.Thread(
            target=self._preload, name="ollama-preload", daemon=True
        )
        self._preload_thread.start()
        # Registered once per model, so that instances replaced by a config
        # switch can still be garbage collected.
        key = (base_url, model)
        if unload_at_exit and key not in _exit_unloads:
            _exit_unloads.add(key)
            atexit.register(_unload_model, base_url, model)

    def _preload(self) -> None:
        """Load the model into Ollama's memory."""
        try:
            logger.info("Preloading model for Ollama")
            logger.debug(
                requests.post(
                    _chat_url(self.base_url),
                    json={"model": self.model, "keep_alive": self.keep_alive},
                    timeout=_PRELOAD_TIMEOUT,
                )
            )
        except requests.exceptions.ConnectionError as e:
            logger.error(f"Failed to preload model: {e}")
            logger.critical(
                "Fail to connect to Ollama backend. Is Ollama server running? Try running `ollama list` to start the server and try again.\nThe AI will repeat 'Error connecting chat endpoint' until the server is running."
            )
        except Exception as e:
            logger.error(f"Failed to preload model: {e}")

    def cleanup(self):
        """Unload the model now, if it is configured to be unloaded at exit."""
        if not self.cleaned and self.unload_at_exit:
            _unload_model(self.base_url, self.model)
            self.cleaned = True
