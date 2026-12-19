// The browser half of the assistant: microphone capture, the avatar, audio
// playback and the latency read-out. All the intelligence is on the server; all
// the presentation is here.

const faceCanvas = document.getElementById("face");
const faceCtx = faceCanvas.getContext("2d");
const dot = document.getElementById("dot");
const statusEl = document.getElementById("status");
const transcriptEl = document.getElementById("transcript");
const replyEl = document.getElementById("reply");
const errorEl = document.getElementById("error");
const micButton = document.getElementById("mic");
const stopButton = document.getElementById("stop");
const sendButton = document.getElementById("send");
const textInput = document.getElementById("text");
const fpsEl = document.getElementById("fps");

let ws = null;
let audioContext = null;
let micStream = null;
let micNode = null;
let micSource = null;
let micOn = false;
let nextPlayTime = 0;
let replyText = "";
let speakingUntil = 0;

const engine = new FaceEngine({ seed: 7 });
engine.setStatus("idle");

const STATUS_LABEL = { idle: "جاهز", listening: "بسمعك...", thinking: "بفكر...", speaking: "بتكلم" };

// -- rendering ------------------------------------------------------------
function sizeCanvas() {
  const cssWidth = faceCanvas.clientWidth || 480;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pixels = Math.round(cssWidth * dpr);
  if (faceCanvas.width !== pixels) {
    faceCanvas.width = pixels;
    faceCanvas.height = pixels;
  }
}

let frames = 0;
let fpsWindowStart = performance.now();
let lastFrameMs = 0;

function loop(nowMs) {
  requestAnimationFrame(loop);
  sizeCanvas();
  const t = nowMs / 1000;

  if (speakingUntil && nowMs / 1000 > speakingUntil) {
    speakingUntil = 0;
    engine.clearTrack();
    engine.setStatus("idle");
    setStatus("idle");
  }

  const state = engine.stateAt(t);
  const started = performance.now();
  Avatar.draw(faceCtx, state, faceCanvas.width);
  lastFrameMs = performance.now() - started;

  frames++;
  if (nowMs - fpsWindowStart >= 1000) {
    const fps = (frames * 1000) / (nowMs - fpsWindowStart);
    if (fpsEl) fpsEl.textContent = `${fps.toFixed(0)} fps · ${lastFrameMs.toFixed(1)} ms/frame`;
    frames = 0;
    fpsWindowStart = nowMs;
  }
}
requestAnimationFrame(loop);

// -- websocket ------------------------------------------------------------
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    ensureAudioContext();
    ws.send(JSON.stringify({ type: "hello", sample_rate: audioContext ? audioContext.sampleRate : 48000 }));
  };
  ws.onclose = () => {
    setStatus("idle");
    statusEl.textContent = "انقطع الاتصال بالسيرفر — أعد تحميل الصفحة";
    micButton.disabled = true;
  };
  ws.onmessage = (event) => {
    if (typeof event.data !== "string") return;
    handleMessage(JSON.parse(event.data));
  };
}

function handleMessage(msg) {
  switch (msg.type) {
    case "state":
      setStatus(msg.state);
      if (msg.state === "listening" || msg.state === "thinking") {
        engine.clearTrack();
        speakingUntil = 0;
      }
      break;
    case "transcript":
      transcriptEl.textContent = msg.text || "(مفيش كلام مسموع)";
      transcriptEl.classList.remove("muted");
      replyText = "";
      replyEl.textContent = "...";
      replyEl.classList.add("muted");
      setChip("t-stt", msg.ms);
      break;
    case "reply_delta":
      replyText += msg.text;
      replyEl.classList.remove("muted");
      replyEl.textContent = replyText;
      break;
    case "reply":
      replyEl.innerHTML = "";
      replyEl.appendChild(document.createTextNode(msg.text));
      if (msg.emotion) {
        const chip = document.createElement("span");
        chip.className = "emotion";
        chip.textContent = msg.emotion;
        replyEl.appendChild(chip);
        engine.setEmotion(msg.emotion, performance.now() / 1000);
      }
      break;
    case "audio":
      enqueueAudio(msg);
      setChip("t-tts", msg.ttfb_ms);
      break;
    case "timings":
      setChip("t-llm", msg.timings.llm_first_token);
      setChip("t-e2e", msg.timings.e2e_first_audio);
      setChip("t-total", msg.timings.e2e_total);
      break;
    case "error":
      errorEl.textContent = `${msg.stage}: ${msg.message}`;
      break;
    default:
      break;
  }
}

function setChip(id, value) {
  const el = document.getElementById(id);
  if (el && value !== undefined && value !== null) el.textContent = Math.round(value);
}

function setStatus(state) {
  dot.className = "dot " + (state || "idle");
  statusEl.textContent = STATUS_LABEL[state] || state;
}

// -- audio playback, and the mouth that follows it -------------------------
function ensureAudioContext() {
  if (!audioContext) {
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    nextPlayTime = audioContext.currentTime;
  }
  if (audioContext.state === "suspended") audioContext.resume();
  return audioContext;
}

function b64ToBytes(b64) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

async function enqueueAudio(msg) {
  const ctx = ensureAudioContext();
  try {
    const bytes = b64ToBytes(msg.mp3_b64);
    const buffer = await ctx.decodeAudioData(bytes.buffer.slice(0));
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    const startAt = Math.max(ctx.currentTime + 0.04, nextPlayTime);
    nextPlayTime = startAt + buffer.duration;
    source.start(startAt);

    // The mouth runs off the audio clock: when this buffer is actually playing,
    // the engine samples the track at (now - startAt).
    const startWallMs = performance.now() + (startAt - ctx.currentTime) * 1000;
    const apply = () => {
      const elapsed = (performance.now() - startWallMs) / 1000;
      if (elapsed < -0.02) {
        setTimeout(apply, 8);
        return;
      }
      engine.setTrack(msg.track || [], msg.track_fps || 60, elapsed);
      engine.setStatus("speaking");
      speakingUntil = (startWallMs + buffer.duration * 1000) / 1000 + 0.25;
      setStatus("speaking");
    };
    apply();
  } catch (err) {
    errorEl.textContent = "تعذر تشغيل الصوت: " + err.message;
  }
}

// -- microphone -----------------------------------------------------------
async function startMic() {
  const ctx = ensureAudioContext();
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
  } catch (err) {
    errorEl.textContent =
      "مش قادر أفتح الميكروفون: " + err.message + " — اسمح للميكروفون من إعدادات المتصفح، أو استخدم خانة الكتابة.";
    return;
  }
  await ctx.audioWorklet.addModule("/static/pcm-worklet.js");
  micSource = ctx.createMediaStreamSource(micStream);
  micNode = new AudioWorkletNode(ctx, "pcm-capture");
  micNode.port.onmessage = (event) => {
    if (ws && ws.readyState === WebSocket.OPEN && micOn) ws.send(event.data);
  };
  micSource.connect(micNode);
  const silent = ctx.createGain();
  silent.gain.value = 0;
  micNode.connect(silent).connect(ctx.destination);
  micOn = true;
  micButton.classList.add("on");
  micButton.textContent = "⏹️ إيقاف الميك";
  setStatus("listening");
}

function stopMic() {
  micOn = false;
  if (micNode) { micNode.disconnect(); micNode = null; }
  if (micSource) { micSource.disconnect(); micSource = null; }
  if (micStream) { micStream.getTracks().forEach((t) => t.stop()); micStream = null; }
  micButton.classList.remove("on");
  micButton.textContent = "🎙️ اتكلم";
  setStatus("idle");
}

micButton.addEventListener("click", () => (micOn ? stopMic() : startMic()));
stopButton.addEventListener("click", () => {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "stop" }));
  engine.clearTrack();
  engine.setStatus("idle");
  speakingUntil = 0;
  if (audioContext) {
    nextPlayTime = audioContext.currentTime;
    audioContext.close();
    audioContext = null;
  }
});
sendButton.addEventListener("click", sendTyped);
textInput.addEventListener("keydown", (e) => { if (e.key === "Enter") sendTyped(); });

function sendTyped() {
  const text = textInput.value.trim();
  if (!text) return;
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  ensureAudioContext();
  textInput.value = "";
  errorEl.textContent = "";
  ws.send(JSON.stringify({ type: "text", text }));
}

// Opening the page with ?say=... sends that text once, which is handy for a
// demo or for checking the whole chain without a microphone.
let autoSaid = false;
function maybeAutoSay() {
  if (autoSaid) return;
  autoSaid = true;
  const say = new URLSearchParams(location.search).get("say");
  if (say) {
    textInput.value = say;
    setTimeout(sendTyped, 300);
  }
}

connect();
