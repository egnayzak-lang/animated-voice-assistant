// Microphone capture: 128-frame blocks of Float32 from the audio graph,
// converted to 16-bit PCM and posted to the page in ~80 ms batches.

class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(0);
    this.target = Math.round(sampleRate * 0.08);
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channel = input[0];
    if (!channel) return true;
    const merged = new Float32Array(this.buffer.length + channel.length);
    merged.set(this.buffer, 0);
    merged.set(channel, this.buffer.length);
    this.buffer = merged;
    while (this.buffer.length >= this.target) {
      const block = this.buffer.slice(0, this.target);
      this.buffer = this.buffer.slice(this.target);
      const pcm = new Int16Array(block.length);
      for (let i = 0; i < block.length; i++) {
        const s = Math.max(-1, Math.min(1, block[i]));
        pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      this.port.postMessage(pcm.buffer, [pcm.buffer]);
    }
    return true;
  }
}

registerProcessor("pcm-capture", PcmCapture);
