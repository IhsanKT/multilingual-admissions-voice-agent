// web/worklet.js
// Runs on the audio thread. Takes float32 mic frames at the AudioContext's
// native rate, resamples to 16 kHz, converts to PCM16, and posts ~40 ms
// buffers to the main thread. Doing this off the main thread keeps capture
// glitch-free while the page is rendering transcript updates.

const TARGET_RATE = 16000;
const FRAME_SAMPLES = 640; // 40 ms at 16 kHz

class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / TARGET_RATE; // `sampleRate` is a worklet global
    this.pos = 0;
    this.pending = [];
    this.muted = true;

    this.port.onmessage = (e) => {
      if (e.data && e.data.type === 'mute') this.muted = e.data.value;
    };
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;

    const channel = input[0];

    if (this.muted) {
      // Keep the resampler phase advancing so unmuting doesn't click.
      this.pos = Math.max(0, this.pos - channel.length);
      return true;
    }

    // Linear interpolation resample to 16 kHz.
    while (this.pos < channel.length) {
      const idx = Math.floor(this.pos);
      const frac = this.pos - idx;
      const a = channel[idx];
      const b = idx + 1 < channel.length ? channel[idx + 1] : a;
      const sample = a + (b - a) * frac;

      // Clamp before scaling: values outside [-1,1] would wrap in int16.
      const clamped = Math.max(-1, Math.min(1, sample));
      this.pending.push(clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff);

      this.pos += this.ratio;
    }
    this.pos -= channel.length;

    while (this.pending.length >= FRAME_SAMPLES) {
      const frame = this.pending.splice(0, FRAME_SAMPLES);
      const pcm = new Int16Array(frame);
      this.port.postMessage(pcm.buffer, [pcm.buffer]);
    }

    return true;
  }
}

registerProcessor('capture-processor', CaptureProcessor);
