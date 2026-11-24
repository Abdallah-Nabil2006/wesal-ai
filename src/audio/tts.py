import asyncio
import io
import queue
import threading
import time
import edge_tts
import pygame
import pyttsx3


class ArabicTTS:
    """
    Non-blocking Arabic Text-to-Speech engine running on a background worker thread.
    Supports Auto-Speak toggle mode and thread-safe offline fallback.
    """

    def __init__(self, voice: str = "ar-EG-SalmaNeural", auto_speak: bool = True):
        # Available Egyptian Arabic voices: "ar-EG-SalmaNeural" (Female), "ar-EG-ShakirNeural" (Male)
        self.voice = voice
        self.auto_speak = auto_speak
        self._queue: queue.Queue[str] = queue.Queue()
        self._running = True
        self._last_spoken_text = ""
        self._last_spoken_time = 0.0

        pygame.mixer.init()

        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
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
        if not text or not text.strip():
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

    def _init_offline_engine(self):
        """Initialize pyttsx3 inside the worker thread and select an Arabic voice if installed."""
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
                print("[Audio Info] No offline Arabic Windows voice installed (install via Windows Speech Settings).")
            return engine
        except Exception:
            return None

    def _worker_loop(self):
        """Background consumer loop that processes queued text sequentially."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        offline_engine = self._init_offline_engine()

        while self._running:
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                loop.run_until_complete(self._speak_edge(text))
            except Exception as e:
                print(f"[Audio Warning] Edge-TTS failed ({e}), switching to offline fallback...")
                self._speak_fallback(text, offline_engine)
            finally:
                self._queue.task_done()

    async def _speak_edge(self, text: str):
        """Stream synthesized audio into memory (RAM) and play without disk I/O."""
        communicate = edge_tts.Communicate(text, self.voice)
        audio_bytes = io.BytesIO()

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_bytes.write(chunk["data"])

        audio_bytes.seek(0)
        pygame.mixer.music.load(audio_bytes)
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy() and self._running:
            time.sleep(0.05)

    def _speak_fallback(self, text: str, offline_engine):
        """Offline TTS fallback when internet connection or Edge-TTS is unavailable."""
        if offline_engine is not None:
            try:
                offline_engine.say(text)
                offline_engine.runAndWait()
                return
            except Exception as e:
                print(f"[Audio Warning] Offline engine error: {e}")
        print(f"[TTS Fallback Output]: {text}")

    def stop(self, wait_for_queue: bool = True):
        """Safely terminate the background worker and release audio resources."""
        if wait_for_queue:
            self._queue.join()
        self._running = False
        self._worker_thread.join(timeout=1.0)
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
            pygame.mixer.quit()


if __name__ == "__main__":
    tts = ArabicTTS(voice="ar-EG-SalmaNeural", auto_speak=True)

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

    # stop() now automatically waits for the queued sentence to finish speaking!
    tts.stop(wait_for_queue=True)
    print("Audio test completed successfully.")