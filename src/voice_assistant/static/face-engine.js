/* The animation engine: everything the face does on its own.
 *
 * Pure functions of time, so the browser and the offline renderer produce the
 * same frames: blinking on a jittered schedule, breathing, a slow gaze drift,
 * spring-damped head motion, emotion that eases in instead of snapping, and the
 * mouth following the viseme track of whatever audio is playing.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.FaceEngine = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const EMOTION_TARGETS = {
    neutral: { browRaise: 0.0, smile: 0.16, eyeOpen: 1.0, gazeY: 0.0, tilt: 0.0 },
    happy: { browRaise: 0.22, smile: 0.92, eyeOpen: 0.96, gazeY: -0.02, tilt: 0.02 },
    thinking: { browRaise: 0.42, smile: -0.12, eyeOpen: 0.88, gazeY: -0.55, tilt: -0.035 },
    surprised: { browRaise: 0.85, smile: 0.05, eyeOpen: 1.28, gazeY: 0.02, tilt: 0.0 },
    sad: { browRaise: -0.42, smile: -0.78, eyeOpen: 0.82, gazeY: 0.34, tilt: -0.02 },
  };

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  const smoothstep = (t) => t * t * (3 - 2 * t);

  class FaceEngine {
    constructor(options) {
      const opts = options || {};
      this.seed = opts.seed === undefined ? 7 : opts.seed;
      this.random = mulberry32(this.seed);
      this.status = "idle";
      this.emotion = "neutral";
      this.emotionChangedAt = -10;
      this.track = null; // {frames: [[open, wide, round], ...], fps, start}
      this.blinks = [];
      this._scheduleBlinks(0, 900);
      this.speechStartedAt = -10;
    }

    _scheduleBlinks(from, to) {
      let t = from + 1.2 + this.random() * 2.6;
      while (t < to) {
        this.blinks.push([t, 0.11 + this.random() * 0.05]);
        t += 2.2 + this.random() * 3.4;
      }
    }

    setStatus(status) {
      if (status === "speaking" && this.status !== "speaking") this.speechStartedAt = -10;
      this.status = status;
    }

    setEmotion(emotion, at) {
      if (!EMOTION_TARGETS[emotion]) emotion = "neutral";
      if (emotion !== this.emotion) {
        this.emotion = emotion;
        this.emotionChangedAt = at === undefined ? 0 : at;
      }
    }

    /** Give the engine the mouth track for the audio that is about to play. */
    setTrack(frames, fps, startTime) {
      this.track = frames && frames.length ? { frames: frames, fps: fps || 60, start: startTime } : null;
      this.speechStartedAt = startTime === undefined ? 0 : startTime;
    }

    clearTrack() {
      this.track = null;
    }

    blinkAt(t) {
      for (let i = 0; i < this.blinks.length; i++) {
        const [start, duration] = this.blinks[i];
        if (t >= start && t <= start + duration) {
          const phase = (t - start) / duration;
          // Fast close, slower open: the way a real blink looks.
          return phase < 0.45 ? smoothstep(phase / 0.45) : 1 - smoothstep((phase - 0.45) / 0.55);
        }
      }
      return 0;
    }

    _mouthAt(t) {
      if (this.track) {
        const { frames, fps, start } = this.track;
        const index = (t - start) * fps;
        if (index >= 0 && index < frames.length - 1) {
          const i0 = Math.floor(index);
          const frac = index - i0;
          const a = frames[i0];
          const b = frames[i0 + 1];
          return {
            mouthOpen: a[0] + (b[0] - a[0]) * frac,
            mouthWide: a[1] + (b[1] - a[1]) * frac,
            mouthRound: a[2] + (b[2] - a[2]) * frac,
          };
        }
      }
      // Not speaking: a resting mouth that still moves a little with breath.
      const idle = 0.04 + 0.03 * Math.max(0, Math.sin(t * 0.9));
      return { mouthOpen: idle, mouthWide: 0.5, mouthRound: 0.5 };
    }

    stateAt(t) {
      const target = EMOTION_TARGETS[this.emotion] || EMOTION_TARGETS.neutral;
      const blend = clamp((t - this.emotionChangedAt) / 0.22, 0, 1);
      const eased = smoothstep(blend);
      const previous = EMOTION_TARGETS.neutral;

      const breathe = Math.sin((2 * Math.PI * t) / 4.4);
      const sway = Math.sin((2 * Math.PI * t) / 9.7 + 0.8);
      const micro = Math.sin((2 * Math.PI * t) / 2.3 + 1.7) * 0.18;

      // A small spring nod when speech starts, decaying over ~0.5 s.
      const sinceSpeech = t - this.speechStartedAt;
      const nod =
        this.status === "speaking" && sinceSpeech >= 0
          ? Math.exp(-sinceSpeech / 0.22) * Math.sin(sinceSpeech * 22) * 0.9
          : 0;

      const mouth = this._mouthAt(t);
      const speaking = this.status === "speaking";

      let gazeX = 0.28 * Math.sin(t * 0.63) + 0.12 * Math.sin(t * 1.7 + 2.1);
      let gazeY = 0.10 * Math.sin(t * 0.51 + 0.4) + (previous.gazeY + (target.gazeY - previous.gazeY) * eased) * 0.6;
      let browRaise = previous.browRaise + (target.browRaise - previous.browRaise) * eased;
      let eyeOpen = previous.eyeOpen + (target.eyeOpen - previous.eyeOpen) * eased;
      const smile = previous.smile + (target.smile - previous.smile) * eased;
      let tilt = (target.tilt - previous.tilt) * eased + 0.006 * Math.sin(t * 0.47);

      if (this.status === "listening") {
        eyeOpen *= 1.06;
        browRaise += 0.1;
        gazeY -= 0.12;
      } else if (this.status === "thinking") {
        gazeX = -0.45 + 0.08 * Math.sin(t * 1.3);
        gazeY = -0.55;
        browRaise += 0.12;
      } else if (speaking) {
        gazeY += 0.05 * Math.sin(t * 1.1);
      }

      return {
        mouthOpen: mouth.mouthOpen,
        mouthWide: mouth.mouthWide,
        mouthRound: mouth.mouthRound,
        smile: clamp(smile, -1, 1),
        browRaise: clamp(browRaise, -1, 1),
        eyeOpen: clamp(eyeOpen, 0.2, 1.4),
        blink: this.blinkAt(t),
        gazeX: clamp(gazeX, -1, 1),
        gazeY: clamp(gazeY, -1, 1),
        headX: sway * 0.7 + micro,
        headY: breathe * 0.45 + nod * 0.6,
        tilt: tilt,
        emotion: this.emotion,
        glow: speaking ? clamp(0.35 + mouth.mouthOpen * 0.9, 0, 1) : 0,
        background: true,
      };
    }
  }

  // Export the class itself, with the targets hanging off it, so the browser
  // can write `new FaceEngine(...)` and Node can `require` it directly.
  FaceEngine.EMOTION_TARGETS = EMOTION_TARGETS;
  return FaceEngine;
});
