"""Local Windows speech and the bounded queue used during normal-speed playback."""

from dataclasses import dataclass
from io import BytesIO
from time import monotonic
import wave

class Speech:
    def __init__(self):
        self.engine = None
        self.error = None
        self.normal_rate = 0
        self.audio_stream = None
        try:
            from win32com.client import Dispatch
            self.engine = Dispatch("SAPI.SpVoice")
            self.normal_rate = int(self.engine.Rate)
        except Exception as exc:
            self.error = f"Windows speech unavailable: {exc}"

    def say(self, text, *, quick=False):
        if self.engine is None:
            return
        # SAPI flags 1 and 2 mean asynchronous and purge existing speech.
        try:
            self.engine.Rate = min(10, self.normal_rate + 4) if quick else self.normal_rate
            self.engine.Speak(text, 3)
            self.audio_stream = None
        except Exception as exc:
            self.engine = None
            self.error = f"Windows speech stopped: {exc}"

    def play_wav(self, data):
        if self.engine is None:
            return False
        try:
            import pythoncom
            from win32com.client import Dispatch, VARIANT

            with wave.open(BytesIO(data), "rb") as audio:
                if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (22050, 1, 2):
                    return False
                pcm = audio.readframes(audio.getnframes())
            stream = Dispatch("SAPI.SpMemoryStream")
            stream.Format.Type = 22  # SAFT22kHz16BitMono
            stream.SetData(VARIANT(pythoncom.VT_ARRAY | pythoncom.VT_UI1, pcm))
            self.engine.SpeakStream(stream, 3)
            self.audio_stream = stream
            return True
        except Exception:
            return False

    def is_idle(self):
        if self.engine is None:
            return True
        try:
            idle = bool(self.engine.WaitUntilDone(0))
            if idle:
                self.audio_stream = None
            return idle
        except Exception as exc:
            self.engine = None
            self.error = f"Windows speech stopped: {exc}"
            return True

    def stop(self):
        self.say("")

    def wait(self, milliseconds):
        if self.engine is not None:
            try:
                self.engine.WaitUntilDone(milliseconds)
            except Exception as exc:
                self.engine = None
                self.error = f"Windows speech stopped: {exc}"


@dataclass(frozen=True)
class PendingSpeech:
    text: str
    captured_at: float
    priority: bool


class RecentSpeech:
    """Keep one waiting phrase, with optional priority interruption."""

    def __init__(self, voice, max_age, now=monotonic, *, interrupt_priority=True):
        self.voice = voice
        self.max_age = max_age
        self.now = now
        self.interrupt_priority = interrupt_priority
        self.clear()

    def clear(self):
        self.pending = None
        self.playing_priority = None

    def offer(self, text, captured_at, priority=False):
        now = self.now()
        if self.pending and now - self.pending.captured_at > self.max_age:
            self.pending = None
        if now - captured_at <= self.max_age:
            if self.pending is None or priority >= self.pending.priority:
                self.pending = PendingSpeech(text, captured_at, priority)
        return self.tick()

    def tick(self):
        pending = self.pending
        if pending is None:
            return None
        if self.now() - pending.captured_at > self.max_age:
            self.pending = None
            return None
        may_interrupt = self.interrupt_priority and pending.priority and self.playing_priority is False
        if not self.voice.is_idle() and not may_interrupt:
            return None
        self.pending = None
        self.playing_priority = pending.priority
        self.voice.say(pending.text, quick=True)
        return pending
