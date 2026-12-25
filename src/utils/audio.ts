class SoundManager {
  private ctx: AudioContext | null = null;
  private muted = false;

  setMuted(muted: boolean) {
    this.muted = muted;
  }

  isMuted(): boolean {
    return this.muted;
  }

  private ensureContext(): AudioContext | null {
    if (this.muted || typeof window === 'undefined') return null;
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return null;
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  private tone(freq: number, duration: number, type: OscillatorType, gainPeak: number, delay = 0) {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const now = ctx.currentTime + delay;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(gainPeak, now + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + duration + 0.02);
  }

  playTilePlace() {
    const jitter = 0.96 + Math.random() * 0.08;
    this.tone(240 * jitter, 0.06, 'triangle', 0.08);
    this.tone(130 * jitter, 0.08, 'sine', 0.05, 0.01);
  }

  playFoundChain() {
    this.tone(330, 0.14, 'triangle', 0.07, 0);
    this.tone(440, 0.16, 'triangle', 0.07, 0.06);
    this.tone(554.37, 0.24, 'triangle', 0.08, 0.12);
  }

  playBuyStock() {
    this.tone(523.25, 0.08, 'sine', 0.06, 0);
    this.tone(659.25, 0.12, 'sine', 0.06, 0.05);
  }

  playMerger() {
    this.tone(220, 0.16, 'sawtooth', 0.035, 0);
    this.tone(277.18, 0.18, 'triangle', 0.06, 0.08);
    this.tone(329.63, 0.25, 'triangle', 0.07, 0.16);
  }

  playVictory() {
    const notes = [392, 493.88, 587.33, 783.99];
    notes.forEach((n, idx) => {
      this.tone(n, 0.28, 'triangle', 0.07, idx * 0.09);
    });
  }

  playClick() {
    this.tone(480, 0.035, 'sine', 0.035);
  }
}

export const sound = new SoundManager();
