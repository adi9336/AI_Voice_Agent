/**
 * AudioWorklet processors for low-latency 16 kHz PCM16 capture and playback.
 * Running audio DSP off the main UI thread avoids frame drops during DOM updates.
 */

class PCMCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.targetRate = (options.processorOptions && options.processorOptions.targetRate) || 16000;
    this.frameSamples = (options.processorOptions && options.processorOptions.frameSamples) || 512;
    this.buffer = new Int16Array(this.frameSamples);
    this.offset = 0;
    this.resamplePos = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || input[0].length === 0) {
      return true;
    }

    const channel = input[0];
    const ratio = sampleRate / this.targetRate;

    // Linear-interpolated resampling from AudioContext native rate (e.g. 48kHz) to 16kHz.
    while (this.resamplePos < channel.length) {
      const idx = Math.floor(this.resamplePos);
      const frac = this.resamplePos - idx;
      const s0 = channel[idx];
      const s1 = idx + 1 < channel.length ? channel[idx + 1] : s0;
      const sample = s0 + frac * (s1 - s0);

      const clamped = Math.max(-1, Math.min(1, sample));
      this.buffer[this.offset++] = clamped < 0 ? clamped * 32768 : clamped * 32767;

      if (this.offset >= this.frameSamples) {
        const out = this.buffer.slice(0);
        this.port.postMessage(out.buffer, [out.buffer]);
        this.offset = 0;
      }

      this.resamplePos += ratio;
    }

    this.resamplePos -= channel.length;
    return true;
  }
}

class PCMPlayerProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.sourceRate = (options.processorOptions && options.processorOptions.sourceRate) || 16000;
    // Ring buffer holding up to 10 seconds of 16 kHz float32 audio.
    this.capacity = this.sourceRate * 10;
    this.ring = new Float32Array(this.capacity);
    this.readIdx = 0;
    this.writeIdx = 0;
    this.available = 0;
    this.readPosFrac = 0;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (msg && msg.type === "clear") {
        this.readIdx = 0;
        this.writeIdx = 0;
        this.available = 0;
        this.readPosFrac = 0;
        return;
      }
      if (msg instanceof ArrayBuffer) {
        const pcm16 = new Int16Array(msg);
        for (let i = 0; i < pcm16.length; i++) {
          if (this.available >= this.capacity) {
            // Overwrite oldest sample if buffer overflows.
            this.readIdx = (this.readIdx + 1) % this.capacity;
            this.available--;
          }
          this.ring[this.writeIdx] = pcm16[i] / 32768.0;
          this.writeIdx = (this.writeIdx + 1) % this.capacity;
          this.available++;
        }
      }
    };
  }

  process(inputs, outputs) {
    const output = outputs[0];
    if (!output || output.length === 0) {
      return true;
    }
    const outChannel = output[0];
    const step = this.sourceRate / sampleRate;

    for (let i = 0; i < outChannel.length; i++) {
      if (this.available <= 1) {
        outChannel[i] = 0;
        continue;
      }
      const s0 = this.ring[this.readIdx];
      const nextIdx = (this.readIdx + 1) % this.capacity;
      const s1 = this.ring[nextIdx];
      outChannel[i] = s0 + this.readPosFrac * (s1 - s0);

      this.readPosFrac += step;
      while (this.readPosFrac >= 1.0 && this.available > 0) {
        this.readPosFrac -= 1.0;
        this.readIdx = (this.readIdx + 1) % this.capacity;
        this.available--;
      }
    }

    return true;
  }
}

registerProcessor("pcm-capture-processor", PCMCaptureProcessor);
registerProcessor("pcm-player-processor", PCMPlayerProcessor);
