import asyncio
import io
import queue
import threading
import time

try:
    import edge_tts
    _EDGE_TTS_AVAILABLE = True
except ImportError:
    edge_tts = None  # type: ignore[assignment]
    _EDGE_TTS_AVAILABLE = False

try:
    import pygame
    _PYGAME_AVAILABLE = True
except ImportError:
    pygame = None  # type: ignore[assignment]
    _PYGAME_AVAILABLE = False

try:
    import pyttsx3
    _PYTTSX3_AVAILABLE = True
except ImportError:
    pyttsx3 = None  # type: ignore[assignment]
    _PYTTSX3_AVAILABLE = False


class ArabicTTS:
    """
    Non-blocking Arabic Text-to-Speech engine running on a background worker thread.
    Supports Auto-Speak toggle mode, RAM-only Edge-TTS playback with timeout,
    and thread-safe offline fallback.
    """

    def __init__(
        self,
        voice: str = "ar-EG-SalmaNeural",
        auto_speak: bool = True,
        edge_timeout: float = 5.0,
    ):
        # Available Egyptian Arabic voices: "ar-EG-SalmaNeural" (Female), "ar-EG-ShakirNeural" (Male)
        self.voice = voice
        self.auto_speak = auto_speak
        self.edge_timeout = edge_timeout
        self._queue: queue.Queue = queue.Queue()
        self._running = True
        self._generation = 0
        self._speaking = False
        self._last_spoken_text = ""
        self._last_spoken_time = 0.0
        self._mixer_ready = False

        if _PYGAME_AVAILABLE:
            try:
                pygame.mixer.init()
                self._mixer_ready = True
            except Exception as exc:
                print(f"[Audio Warning] pygame mixer init failed ({exc}); using offline fallback.")

        self._worker_thread = threading.Thread(
            target=self._worker_loop, daemon=True, name="ArabicTTS-Worker"
        )
        self._worker_thread.start()

    def toggle_auto_speak(self) -> bool:
        """Toggle automatic speech output on or off."""
        self.auto_speak = not self.auto_speak
        state = "ON" if self.auto_speak else "OFF"
        print(f"[Audio] Auto-Speak mode is now: {state}")
        return self.auto_speak

    def speak(self, text: str, force: bool = False):
        """
        Enqueue Arabic text for non-blocking playback.
        Does not speak if auto_speak is False unless force=True is passed.
        """
        if not self._running or not text or not text.strip():
            return

        if not self.auto_speak and not force:
            return

        clean_text = text.strip()
        now = time.time()

        # Prevent duplicate speech of the exact same phrase within 2 seconds
        if clean_text == self._last_spoken_text and (now - self._last_spoken_time) < 2.0:
            return

        self._last_spoken_text = clean_text
        self._last_spoken_time = now
        self._queue.put(clean_text)

    def speak_latest(self, text: str, force: bool = False) -> None:
        """ينطق أحدث نص فقط، ويسقط أي نص قديم ما زال منتظرًا أو قيد التشغيل."""
        if not self._running or not text or not text.strip():
            return

        if not self.auto_speak and not force:
            return

        clean_text = text.strip()
        now = time.time()

        if (
            not force
            and clean_text == self._last_spoken_text
            and (now - self._last_spoken_time) < 2.0
        ):
            return

        self._last_spoken_text = clean_text
        self._last_spoken_time = now
        self._generation += 1
        self._drop_pending()
        self._queue.put((self._generation, clean_text))

    def _drop_pending(self) -> None:
        """يفرّغ قائمة الانتظار من أي نص لم يبدأ بعد."""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return
            self._queue.task_done()

    def is_speaking(self) -> bool:
        """هل هناك نطق جارٍ الآن أو نص منتظر؟"""
        return self._speaking or not self._queue.empty()

    def _init_offline_engine(self):
        """Initialize pyttsx3 inside the worker thread and select an Arabic voice if installed."""
        if not _PYTTSX3_AVAILABLE:
            return None

        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 160)
            arabic_voice_found = False
            for v in engine.getProperty("voices"):
                if "arabic" in v.name.lower() or "ar-" in v.id.lower() or "ar_" in v.id.lower():
                    engine.setProperty("voice", v.id)
                    arabic_voice_found = True
                    break
            if not arabic_voice_found:
                print(
                    "[Audio Info] No offline Arabic Windows voice installed "
                    "(install via Windows Speech Settings)."
                )
            return engine
        except Exception:
            return None

    def _worker_loop(self):
        """Background consumer loop that processes queued text sequentially."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        offline_engine = self._init_offline_engine()

        try:
            while self._running:
                try:
                    item = self._queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                generation, text = item if isinstance(item, tuple) else (None, item)
                if generation is not None and generation != self._generation:
                    self._queue.task_done()
                    continue

                self._speaking = True
                try:
                    if _EDGE_TTS_AVAILABLE and self._mixer_ready:
                        loop.run_until_complete(
                            asyncio.wait_for(
                                self._speak_edge(text, generation),
                                timeout=self.edge_timeout,
                            )
                        )
                    else:
                        self._speak_fallback(text, offline_engine)
                except Exception as exc:
                    print(f"[Audio Warning] Edge-TTS failed ({exc}), switching to offline fallback...")
                    self._speak_fallback(text, offline_engine)
                finally:
                    self._speaking = False
                    self._queue.task_done()
        finally:
            loop.close()

    async def _speak_edge(self, text: str, generation: int | None = None):
        """Stream synthesized audio into memory (RAM) and play without disk I/O."""
        communicate = edge_tts.Communicate(text, self.voice)
        audio_bytes = io.BytesIO()

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_bytes.write(chunk["data"])

        if audio_bytes.tell() == 0:
            raise RuntimeError("Empty audio stream received from Edge-TTS")

        audio_bytes.seek(0)
        pygame.mixer.music.load(audio_bytes, "mp3")
        pygame.mixer.music.play()

        try:
            while pygame.mixer.music.get_busy() and self._running:
                if generation is not None and generation != self._generation:
                    pygame.mixer.music.stop()
                    break
                time.sleep(0.05)
        finally:
            if hasattr(pygame.mixer.music, "unload"):
                try:
                    pygame.mixer.music.unload()
                except Exception:
                    pass

    def _speak_fallback(self, text: str, offline_engine):
        """Offline TTS fallback when internet connection or Edge-TTS is unavailable."""
        if offline_engine is not None:
            try:
                offline_engine.say(text)
                offline_engine.runAndWait()
                return
            except Exception as exc:
                print(f"[Audio Warning] Offline engine error: {exc}")
        print(f"[TTS Fallback Output]: {text}")

    def stop(self, wait_for_queue: bool = True):
        """Safely terminate the background worker and release audio resources."""
        if not self._running:
            return

        if wait_for_queue:
            self._queue.join()

        self._running = False

        # Stop active playback first so the worker loop exits immediately
        if self._mixer_ready and _PYGAME_AVAILABLE and pygame.mixer.get_init():
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass

        if self._worker_thread.is_alive() and self._worker_thread is not threading.current_thread():
            self._worker_thread.join(timeout=2.0)

        if self._mixer_ready and _PYGAME_AVAILABLE and pygame.mixer.get_init():
            try:
                pygame.mixer.quit()
            except Exception:
                pass
            self._mixer_ready = False

    def __enter__(self) -> "ArabicTTS":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.stop(wait_for_queue=False)
        return False


if __name__ == "__main__":
    with ArabicTTS(voice="ar-EG-SalmaNeural", auto_speak=True) as tts:
        print("1. Testing Auto-Speak mode...")
        tts.speak("تم التعرف على كلمة سلام")

        print("Main thread remains unblocked...")
        time.sleep(4)

        print("\n2. Testing muted mode...")
        tts.toggle_auto_speak()
        tts.speak("لن يتم نطق هذه الجملة")
        time.sleep(1)

        print("\n3. Re-enabling Auto-Speak mode...")
        tts.toggle_auto_speak()
        tts.speak("هذه الجملة سيتم نطقها الآن")

        tts.stop(wait_for_queue=True)
    print("Audio test completed successfully.")