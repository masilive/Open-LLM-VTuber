from abc import ABC, abstractmethod


class VADInterface(ABC):
    @abstractmethod
    def detect_speech(self, audio_data: bytes):
        """
        Detect if there is voice activity in the audio data.
        :param audio_data: Input audio data
        :return: Returns a sequence of audio bytes containing human voice if voice activity is detected
        """

    def new_session(self) -> "VADInterface":
        """Return an engine that is safe to use for one client's audio stream.

        Engines that keep per-stream state must override this so that clients
        never share it. Stateless engines can use the default.

        Returns:
            The engine to use for a new client session.
        """
        return self
