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
    and thread-safe offline fallback with a temporary circuit breaker.
    """

    def __init__(
        self,
        voice: str = "ar-EG-SalmaNeural",
        auto_speak: bool = True,
        edge_timeout: float = 5.0,
        edge_cooldown_seconds: float = 45.0,
    ):
        # Available Egyptian Arabic voices: "ar-EG-SalmaNeural" (Female), "ar-EG-ShakirNeural" (Male)
        self.voice = voice
        self.auto_speak = auto_speak
        self.edge_timeout = edge_timeout
        # مدة تجاهل Edge-TTS بعد فشل اتصال (Circuit Breaker)
        self.edge_cooldown_seconds = edge_cooldown_seconds
        self._queue: queue.Queue = queue.Queue()
        # يحمي المتغيرات المشتركة بين الخيط الرئيسي وخيط العامل
        self._lock = threading.RLock()
        self._running = True
        self._generation = 0
        self._speaking = False
        self._last_spoken_text = ""
        self._last_spoken_time = 0.0
        self._edge_cooldown_until = 0.0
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
        with self._lock:
            self.auto_speak = not self.auto_speak
            enabled = self.auto_speak
        print(f"[Audio] Auto-Speak mode is now: {'ON' if enabled else 'OFF'}")
        return enabled

    def speak(self, text: str, force: bool = False):
        """
        Enqueue Arabic text for non-blocking playback.
        Does not speak if auto_speak is False unless force=True is passed.
        """
        if not text or not text.strip():
            return

        clean_text = text.strip()
        now = time.time()

        with self._lock:
            if not self._running:
                return
            if not self.auto_speak and not force:
                return
            # Prevent duplicate speech of the exact same phrase within 2 seconds
            if clean_text == self._last_spoken_text and (now - self._last_spoken_time) < 2.0:
                return
            self._last_spoken_text = clean_text
            self._last_spoken_time = now

        self._queue.put(clean_text)

    def speak_latest(self, text: str, force: bool = False) -> None:
        """ينطق أحدث نص فقط، ويسقط أي نص قديم ما زال منتظرًا أو قيد التشغيل."""
        if not text or not text.strip():
            return

        clean_text = text.strip()
        now = time.time()

        with self._lock:
            if not self._running:
                return
            if not self.auto_speak and not force:
                return
            if (
                not force
                and clean_text == self._last_spoken_text
                and (now - self._last_spoken_time) < 2.0
            ):
                return
            self._last_spoken_text = clean_text
            self._last_spoken_time = now
            # رقم جديد يلغي أي طلب قديم فورًا
            self._generation += 1
            generation = self._generation

        self._drop_pending()
        self._queue.put((generation, clean_text))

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
        with self._lock:
            speaking = self._speaking
        return speaking or not self._queue.empty()

    def _is_stale(self, generation: int | None) -> bool:
        """هل صار هذا الطلب قديماً بعد وصول نص أحدث؟"""
        if generation is None:
            return False
        with self._lock:
            return generation != self._generation

    def edge_cooldown_active(self) -> bool:
        """هل ما زال Edge-TTS في فترة التجاهل بعد فشل اتصال؟"""
        return time.monotonic() < self._edge_cooldown_until

    def _edge_available(self) -> bool:
        """Circuit Breaker: بعد فشل اتصال نتجاهل Edge-TTS مؤقتًا ونروح للأوفلاين."""
        return (
            _EDGE_TTS_AVAILABLE
            and self._mixer_ready
            and not self.edge_cooldown_active()
        )

    def _trip_edge_cooldown(self) -> None:
        """يفتح فترة تجاهل قصيرة لـ Edge-TTS بدل انتظار مهلة كاملة مع كل كلمة."""
        self._edge_cooldown_until = time.monotonic() + self.edge_cooldown_seconds
        print(
            "[Audio] Edge-TTS غير متاح الآن — التوجيه للأوفلاين لمدة "
            f"{self.edge_cooldown_seconds:.0f} ثانية."
        )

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

    @staticmethod
    def _close_offline_engine(offline_engine) -> None:
        """إغلاق محرك pyttsx3 بأمان عند نهاية الخيط العامل."""
        if offline_engine is None:
            return
        try:
            offline_engine.stop()
        except Exception:
            pass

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
                if self._is_stale(generation):
                    self._queue.task_done()
                    continue

                with self._lock:
                    self._speaking = True
                try:
                    if self._edge_available():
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
                    self._trip_edge_cooldown()
                    self._speak_fallback(text, offline_engine)
                finally:
                    with self._lock:
                        self._speaking = False
                    self._queue.task_done()
        finally:
            self._close_offline_engine(offline_engine)
            loop.close()

    async def _speak_edge(self, text: str, generation: int | None = None):
        """Stream synthesized audio into memory (RAM) and play without disk I/O."""
        communicate = edge_tts.Communicate(text, self.voice)
        audio_bytes = io.BytesIO()

        async for chunk in communicate.stream():
            # نص أحدث وصل أثناء التحميل: اسقط الطلب القديم فورًا
            if self._is_stale(generation):
                return
            if chunk["type"] == "audio":
                audio_bytes.write(chunk["data"])

        if audio_bytes.tell() == 0:
            raise RuntimeError("Empty audio stream received from Edge-TTS")

        audio_bytes.seek(0)
        pygame.mixer.music.load(audio_bytes, "mp3")
        pygame.mixer.music.play()

        try:
            while pygame.mixer.music.get_busy() and self._running:
                if self._is_stale(generation):
                    pygame.mixer.music.stop()
                    break
                await asyncio.sleep(0.05)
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
        with self._lock:
            if not self._running:
                return

        if wait_for_queue:
            self._queue.join()

        with self._lock:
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
