import numpy as np


class VADStreamer:
    """Streaming voice-activity detection over Silero VAD (ONNX).

    Feed it arbitrary-sized PCM16 chunks; it buffers them into fixed frames,
    scores each one, and returns the complete utterance as bytes once it sees
    enough trailing silence.

    [FIX] Silero v5+ is stateful across a 64-sample *context* window that must
    be prepended to every 512-sample frame -- the model input is 576 samples,
    not 512. Feeding a bare 512-sample frame makes it return ~0.0005 for
    everything, including clear speech. That is what the old "energy override"
    was compensating for: the comment about an "Upsampling Ghost" where
    "Prob is 0.0005 but Energy is 0.17" was this bug, not a resampling
    artefact. Measured on assets/-grade Malayalam speech:
        without context: 0/155 frames above threshold (max prob 0.003)
        with context   : 130/155 frames above threshold (max prob 1.000)
    """

    def __init__(self, sample_rate=16000, threshold=0.35, min_energy=0.005):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.min_energy = min_energy

        if sample_rate == 8000:
            self.window_size_samples = 256
            self.context_size = 32
        else:
            self.window_size_samples = 512
            self.context_size = 64

        # Safety net only. With the VAD working this should rarely fire; it
        # is kept for very loud speech that somehow scores low.
        self.energy_override = 0.15

        self.buffer = bytearray()
        self.speech_buffer = bytearray()
        self.in_speech = False
        self.silence_duration = 0

        # 512 samples @16 kHz = 32 ms per frame; 25 frames = 0.8 s of silence
        # marks the end of an utterance.
        self.max_silence_chunks = 25
        self.max_speech_buffer = 15 * sample_rate * 2  # 15 s hard cap

        self.session = None
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.context_size, dtype=np.float32)
        self._sr = np.array(sample_rate, dtype=np.int64)

        self.load_model()
        self.debug_counter = 0

    def load_model(self):
        try:
            import onnxruntime

            options = onnxruntime.SessionOptions()
            options.log_severity_level = 3
            self.session = onnxruntime.InferenceSession(
                "models/silero_vad.onnx", options, providers=["CPUExecutionProvider"]
            )
            print(f"✅ VAD Loaded (SR: {self.sample_rate})")
        except Exception as e:
            print(f"❌ VAD Load Failed: {e}")
            print("   Download it to models/silero_vad.onnx:")
            print("   https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx")

    def _reset_stream_state(self):
        """Clear per-utterance model state so the next utterance starts clean."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.context_size, dtype=np.float32)

    def _speech_prob(self, samples: np.ndarray) -> float:
        """Score one frame. `samples` is exactly window_size_samples long."""
        if not self.session:
            return 0.0
        try:
            # Prepend the tail of the previous frame -- this is the part the
            # original implementation was missing.
            frame = np.concatenate([self._context, samples]).reshape(1, -1)
            outputs = self.session.run(
                None, {"input": frame, "sr": self._sr, "state": self._state}
            )
            self._state = outputs[1]
            self._context = samples[-self.context_size:]
            return float(outputs[0][0][0])
        except Exception as e:
            print(f"⚠️ VAD inference error: {e}")
            return 0.0

    def process_chunk(self, chunk):
        """Returns the utterance as bytes when one completes, else None."""
        self.buffer.extend(chunk)
        required_bytes = self.window_size_samples * 2
        detected_utterance = None

        while len(self.buffer) >= required_bytes:
            frame_bytes = bytes(self.buffer[:required_bytes])
            del self.buffer[:required_bytes]

            samples = np.frombuffer(frame_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            energy = float(np.abs(samples).mean())
            speech_prob = self._speech_prob(samples)

            self.debug_counter += 1
            if self.debug_counter % 20 == 0 and energy > 0.005:
                status = "🔴 REC" if self.in_speech else "⚪ WAITING"
                print(f"[VAD] {status} | Energy: {energy:.4f} | Prob: {speech_prob:.4f}", end="\r")

            ai_trigger = speech_prob > self.threshold and energy > self.min_energy
            force_trigger = energy > self.energy_override
            is_speech = ai_trigger or force_trigger

            if is_speech:
                if not self.in_speech:
                    trigger = "AI" if ai_trigger else "ENERGY"
                    print(f"\n[VAD] 🗣️ Speech Started (Trigger: {trigger}, Prob: {speech_prob:.3f})")
                    self.in_speech = True
                    self.speech_buffer = bytearray()
                self.speech_buffer.extend(frame_bytes)
                self.silence_duration = 0
            elif self.in_speech:
                # Keep trailing silence in the buffer: Whisper transcribes
                # more accurately with a little room after the last word.
                self.speech_buffer.extend(frame_bytes)
                self.silence_duration += 1

                if self.silence_duration > self.max_silence_chunks:
                    detected_utterance = bytes(self.speech_buffer)
                    self.in_speech = False
                    self.speech_buffer = bytearray()
                    self.silence_duration = 0
                    self._reset_stream_state()
                    print(f"\n[VAD] 📦 Captured {len(detected_utterance)} bytes")

            # Hard cap so a stuck-open mic cannot buffer forever.
            if self.in_speech and len(self.speech_buffer) > self.max_speech_buffer:
                detected_utterance = bytes(self.speech_buffer)
                self.in_speech = False
                self.speech_buffer = bytearray()
                self.silence_duration = 0
                self._reset_stream_state()
                print(f"\n[VAD] 📦 Max length reached, captured {len(detected_utterance)} bytes")

        return detected_utterance
