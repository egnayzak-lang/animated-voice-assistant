/* The avatar: a layered, hand-built 2D character drawn on a canvas.
 *
 * Every shape is a path with its own gradient, so the character has form rather
 * than flat fills: the face has a light side and a shadow side, the hair has a
 * back layer, a fringe and a shine, the eyes have a lid, a lash line, an iris
 * with a rim and a catchlight, and the mouth morphs through viseme shapes
 * instead of opening as one oval.
 *
 * The same file runs in the browser (window.Avatar) and in Node
 * (module.exports), which is how the demo video and the screenshots are
 * rendered with exactly the code the page runs.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.Avatar = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const PALETTE = {
    skin: "#f6c9a5",
    skinLight: "#ffe6cd",
    skinMid: "#edb98f",
    skinShadow: "#d09a74",
    skinDeep: "#b47c5b",
    hairDark: "#191110",
    hairMid: "#2b1d18",
    hairLight: "#4a3025",
    hairShine: "#7a5340",
    brow: "#201614",
    sclera: "#fdfbf7",
    irisRim: "#4a2d18",
    irisMid: "#a06a35",
    irisLight: "#e0b070",
    pupil: "#150e0b",
    lip: "#c8757d",
    lipDark: "#a45762",
    lipLight: "#e59aa0",
    mouthIn: "#43171f",
    teeth: "#fffaf2",
    tongue: "#c9767d",
    cloth: "#1e3547",
    clothLight: "#2b4d64",
    collar: "#3a6883",
  };

  const EMOTION_COLOR = {
    neutral: [120, 214, 206],
    happy: [255, 186, 96],
    thinking: [130, 168, 255],
    surprised: [255, 214, 120],
    sad: [148, 168, 205],
  };

  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

  function radial(ctx, x, y, r0, r1, stops) {
    const g = ctx.createRadialGradient(x, y, r0, x, y, r1);
    for (const [offset, color] of stops) g.addColorStop(offset, color);
    return g;
  }

  function linear(ctx, x0, y0, x1, y1, stops) {
    const g = ctx.createLinearGradient(x0, y0, x1, y1);
    for (const [offset, color] of stops) g.addColorStop(offset, color);
    return g;
  }

  const rgba = (rgb, alpha) => "rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + "," + alpha + ")";

  /* ---------------------------------------------------------------- paths */

  function headPath(ctx, S) {
    const W = S, H = S;
    ctx.beginPath();
    ctx.moveTo(0.5 * W, 0.155 * H);
    ctx.bezierCurveTo(0.678 * W, 0.158 * H, 0.742 * W, 0.30 * H, 0.735 * W, 0.435 * H);
    ctx.bezierCurveTo(0.729 * W, 0.545 * H, 0.676 * W, 0.645 * H, 0.578 * W, 0.694 * H);
    ctx.bezierCurveTo(0.538 * W, 0.714 * H, 0.462 * W, 0.714 * H, 0.422 * W, 0.694 * H);
    ctx.bezierCurveTo(0.324 * W, 0.645 * H, 0.271 * W, 0.545 * H, 0.265 * W, 0.435 * H);
    ctx.bezierCurveTo(0.258 * W, 0.30 * H, 0.322 * W, 0.158 * H, 0.5 * W, 0.155 * H);
    ctx.closePath();
  }

  function eyePath(ctx, cx, cy, w, h) {
    ctx.beginPath();
    ctx.moveTo(cx - w, cy + h * 0.10);
    ctx.bezierCurveTo(cx - w * 0.66, cy - h * 0.92, cx - w * 0.20, cy - h * 1.10, cx + w * 0.06, cy - h * 0.78);
    ctx.bezierCurveTo(cx + w * 0.46, cy - h * 1.02, cx + w * 0.84, cy - h * 0.56, cx + w, cy + h * 0.08);
    ctx.bezierCurveTo(cx + w * 0.74, cy + h * 0.94, cx + w * 0.12, cy + h * 1.10, cx - w * 0.34, cy + h * 0.88);
    ctx.bezierCurveTo(cx - w * 0.64, cy + h * 0.76, cx - w * 0.86, cy + h * 0.44, cx - w, cy + h * 0.10);
    ctx.closePath();
  }

  function browPath(ctx, S, side, cy, lift, arch) {
    const W = S, H = S;
    const innerX = 0.5 * W + side * 0.028 * W;
    const outerX = 0.5 * W + side * 0.148 * W;
    const y = cy * H - lift * H;
    const innerY = y + 0.006 * H;
    const outerY = y + 0.012 * H + (1 - arch) * 0.008 * H;
    const topY = y - 0.014 * H - arch * 0.010 * H;
    ctx.beginPath();
    ctx.moveTo(innerX, innerY);
    ctx.quadraticCurveTo(innerX + side * 0.040 * W, topY, outerX, outerY);
    ctx.quadraticCurveTo(innerX + side * 0.050 * W, topY + 0.018 * H, innerX + side * 0.004 * W, innerY + 0.012 * H);
    ctx.closePath();
  }

  /* ----------------------------------------------------------------- draw */

  function draw(ctx, state, size) {
    const S = size;
    const s = Object.assign(
      {
        mouthOpen: 0,
        mouthWide: 0.5,
        mouthRound: 0.5,
        smile: 0.15,
        browRaise: 0,
        eyeOpen: 1,
        blink: 0,
        gazeX: 0,
        gazeY: 0,
        headX: 0,
        headY: 0,
        tilt: 0,
        emotion: "neutral",
        glow: 0,
        background: true,
      },
      state || {}
    );

    ctx.save();
    ctx.clearRect(0, 0, S, S);
    if (s.background) drawBackdrop(ctx, S, s);

    ctx.save();
    ctx.translate(S * 0.5 + s.headX * S * 0.012, S * 0.5 + s.headY * S * 0.010);
    ctx.rotate(s.tilt);
    ctx.translate(-S * 0.5, -S * 0.5);

    drawBody(ctx, S);
    drawHairBack(ctx, S, s);
    drawEars(ctx, S);
    drawFace(ctx, S, s);
    drawEyes(ctx, S, s);
    drawBrows(ctx, S, s);
    drawNose(ctx, S, s);
    drawMouth(ctx, S, s);
    drawHairFront(ctx, S, s);

    ctx.restore();
    ctx.restore();
  }

  function drawBackdrop(ctx, S, s) {
    const accent = EMOTION_COLOR[s.emotion] || EMOTION_COLOR.neutral;
    ctx.fillStyle = radial(ctx, S * 0.5, S * 0.40, S * 0.04, S * 0.80, [
      [0, "rgba(56,78,114,1)"],
      [0.5, "rgba(23,34,52,1)"],
      [1, "rgba(10,16,25,1)"],
    ]);
    ctx.fillRect(0, 0, S, S);

    if (s.glow > 0.02) {
      const radius = S * (0.335 + 0.008 * Math.sin(s.glow * Math.PI));
      ctx.save();
      ctx.globalAlpha = clamp(s.glow, 0, 1) * 0.5;
      ctx.strokeStyle = rgba(accent, 0.9);
      ctx.lineWidth = S * 0.006;
      ctx.beginPath();
      ctx.arc(S * 0.5, S * 0.44, radius, 0, Math.PI * 2);
      ctx.stroke();
      ctx.globalAlpha = clamp(s.glow, 0, 1) * 0.18;
      ctx.lineWidth = S * 0.02;
      ctx.beginPath();
      ctx.arc(S * 0.5, S * 0.44, radius * 1.04, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  function drawBody(ctx, S) {
    const W = S, H = S;
    ctx.beginPath();
    ctx.moveTo(0.07 * W, 1.03 * H);
    ctx.bezierCurveTo(0.11 * W, 0.885 * H, 0.30 * W, 0.815 * H, 0.395 * W, 0.795 * H);
    ctx.bezierCurveTo(0.44 * W, 0.785 * H, 0.56 * W, 0.785 * H, 0.605 * W, 0.795 * H);
    ctx.bezierCurveTo(0.70 * W, 0.815 * H, 0.89 * W, 0.885 * H, 0.93 * W, 1.03 * H);
    ctx.closePath();
    ctx.fillStyle = linear(ctx, 0.15 * W, 0.80 * H, 0.85 * W, 1.02 * H, [
      [0, PALETTE.clothLight],
      [0.55, PALETTE.cloth],
      [1, "#13222f"],
    ]);
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(0.405 * W, 0.788 * H);
    ctx.quadraticCurveTo(0.5 * W, 0.885 * H, 0.595 * W, 0.788 * H);
    ctx.quadraticCurveTo(0.5 * W, 0.835 * H, 0.405 * W, 0.788 * H);
    ctx.closePath();
    ctx.fillStyle = PALETTE.collar;
    ctx.globalAlpha = 0.45;
    ctx.fill();
    ctx.globalAlpha = 1;

    ctx.beginPath();
    ctx.moveTo(0.432 * W, 0.60 * H);
    ctx.bezierCurveTo(0.429 * W, 0.70 * H, 0.431 * W, 0.77 * H, 0.432 * W, 0.80 * H);
    ctx.lineTo(0.568 * W, 0.80 * H);
    ctx.bezierCurveTo(0.569 * W, 0.77 * H, 0.571 * W, 0.70 * H, 0.568 * W, 0.60 * H);
    ctx.closePath();
    ctx.fillStyle = linear(ctx, 0.44 * W, 0.60 * H, 0.56 * W, 0.80 * H, [
      [0, PALETTE.skinShadow],
      [0.45, PALETTE.skinMid],
      [1, PALETTE.skinShadow],
    ]);
    ctx.fill();

    ctx.save();
    ctx.beginPath();
    ctx.rect(0.44 * W, 0.58 * H, 0.12 * W, 0.14 * H);
    ctx.clip();
    ctx.fillStyle = radial(ctx, 0.5 * W, 0.60 * H, 0.01 * S, 0.13 * S, [
      [0, "rgba(112,66,44,0.6)"],
      [1, "rgba(112,66,44,0)"],
    ]);
    ctx.fillRect(0.42 * W, 0.56 * H, 0.16 * W, 0.20 * H);
    ctx.restore();
  }

  function drawHairBack(ctx, S, s) {
    const W = S, H = S;
    const sway = (s.headX || 0) * 0.004;
    ctx.beginPath();
    ctx.moveTo(0.5 * W, 0.118 * H);
    ctx.bezierCurveTo(0.755 * W + sway * W, 0.122 * H, 0.775 * W + sway * W, 0.30 * H, 0.752 * W + sway * W, 0.425 * H);
    ctx.bezierCurveTo(0.744 * W, 0.462 * H, 0.726 * W, 0.478 * H, 0.706 * W, 0.470 * H);
    ctx.lineTo(0.294 * W, 0.470 * H);
    ctx.bezierCurveTo(0.274 * W, 0.478 * H, 0.256 * W, 0.462 * H, 0.248 * W - sway * W, 0.425 * H);
    ctx.bezierCurveTo(0.225 * W - sway * W, 0.30 * H, 0.245 * W - sway * W, 0.122 * H, 0.5 * W, 0.118 * H);
    ctx.closePath();
    ctx.fillStyle = linear(ctx, 0.3 * W, 0.14 * H, 0.74 * W, 0.46 * H, [
      [0, PALETTE.hairMid],
      [0.5, PALETTE.hairDark],
      [1, "#0f0a09"],
    ]);
    ctx.fill();
  }

  function drawEars(ctx, S) {
    const W = S, H = S;
    for (const side of [-1, 1]) {
      const cx = 0.5 * W + side * 0.222 * W;
      ctx.beginPath();
      ctx.ellipse(cx, 0.445 * H, 0.028 * W, 0.048 * H, 0, 0, Math.PI * 2);
      ctx.fillStyle = linear(ctx, cx - 0.02 * W, 0.40 * H, cx + 0.02 * W, 0.49 * H, [
        [0, PALETTE.skinMid],
        [1, PALETTE.skinShadow],
      ]);
      ctx.fill();
      ctx.beginPath();
      ctx.ellipse(cx + side * 0.005 * W, 0.448 * H, 0.013 * W, 0.028 * H, 0, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(158,98,72,0.45)";
      ctx.fill();
    }
  }

  function drawFace(ctx, S, s) {
    const W = S, H = S;

    headPath(ctx, S);
    ctx.fillStyle = linear(ctx, 0.30 * W, 0.18 * H, 0.72 * W, 0.70 * H, [
      [0, PALETTE.skinLight],
      [0.42, PALETTE.skin],
      [1, PALETTE.skinMid],
    ]);
    ctx.fill();

    ctx.save();
    headPath(ctx, S);
    ctx.clip();

    ctx.fillStyle = radial(ctx, 0.685 * W, 0.44 * H, 0.02 * S, 0.26 * S, [
      [0, "rgba(150,92,64,0.38)"],
      [1, "rgba(150,92,64,0)"],
    ]);
    ctx.fillRect(0, 0, S, S);

    ctx.fillStyle = radial(ctx, 0.36 * W, 0.38 * H, 0.01 * S, 0.18 * S, [
      [0, "rgba(255,238,216,0.5)"],
      [1, "rgba(255,238,216,0)"],
    ]);
    ctx.fillRect(0, 0, S, S);

    ctx.fillStyle = radial(ctx, 0.48 * W, 0.245 * H, 0.01 * S, 0.13 * S, [
      [0, "rgba(255,246,232,0.45)"],
      [1, "rgba(255,246,232,0)"],
    ]);
    ctx.fillRect(0, 0, S, S);

    const blushAlpha = clamp(0.16 + Math.max(0, s.smile) * 0.30, 0, 0.46);
    for (const side of [-1, 1]) {
      const bx = 0.5 * W + side * 0.128 * W;
      const by = 0.552 * H;
      ctx.fillStyle = radial(ctx, bx, by, 0.004 * S, 0.058 * S, [
        [0, "rgba(224,118,114," + blushAlpha + ")"],
        [1, "rgba(224,118,114,0)"],
      ]);
      ctx.beginPath();
      ctx.ellipse(bx, by, 0.060 * W, 0.032 * H, 0, 0, Math.PI * 2);
      ctx.fill();
    }

    // Under-eye softness and jaw shading
    ctx.fillStyle = radial(ctx, 0.5 * W, 0.755 * H, 0.01 * S, 0.11 * S, [
      [0, "rgba(150,95,68,0.25)"],
      [1, "rgba(150,95,68,0)"],
    ]);
    ctx.fillRect(0, 0, S, S);
    ctx.restore();
  }

  function drawEyes(ctx, S, s) {
    const W = S, H = S;
    const eyeW = 0.062 * W;
    const eyeH = 0.033 * H;
    const openness = clamp((s.eyeOpen || 1) * (1 - clamp(s.blink, 0, 1)), 0.06, 1.3);

    for (const side of [-1, 1]) {
      const cx = 0.5 * W + side * 0.087 * W;
      const cy = 0.432 * H;

      // Socket shadow
      ctx.save();
      eyePath(ctx, cx, cy, eyeW * 1.18, eyeH * 1.30);
      ctx.fillStyle = "rgba(168,108,78,0.14)";
      ctx.fill();
      ctx.restore();

      // Sclera
      ctx.save();
      eyePath(ctx, cx, cy, eyeW, eyeH * openness);
      ctx.fillStyle = linear(ctx, cx, cy - eyeH, cx, cy + eyeH, [
        [0, "#efe8e0"],
        [1, PALETTE.sclera],
      ]);
      ctx.fill();
      ctx.restore();

      // Iris, pupil, catchlights
      ctx.save();
      eyePath(ctx, cx, cy, eyeW, eyeH * openness);
      ctx.clip();

      const gazeX = (s.gazeX || 0) * eyeW * 0.26;
      const gazeY = (s.gazeY || 0) * eyeH * 0.26;
      const irisR = Math.min(eyeH * 0.86 * Math.max(0.62, openness), eyeW * 0.38);
      const ix = cx + gazeX;
      const iy = cy + gazeY + eyeH * 0.04;

      ctx.beginPath();
      ctx.arc(ix, iy, irisR, 0, Math.PI * 2);
      ctx.fillStyle = radial(ctx, ix - irisR * 0.25, iy - irisR * 0.3, irisR * 0.1, irisR * 1.05, [
        [0, PALETTE.irisLight],
        [0.5, PALETTE.irisMid],
        [1, PALETTE.irisRim],
      ]);
      ctx.fill();

      ctx.beginPath();
      ctx.arc(ix, iy, irisR * 0.5, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE.pupil;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(ix - irisR * 0.32, iy - irisR * 0.36, irisR * 0.28, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255,255,255,0.95)";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(ix + irisR * 0.30, iy + irisR * 0.36, irisR * 0.12, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255,255,255,0.5)";
      ctx.fill();

      // Lid shadow across the top of the eye
      ctx.fillStyle = linear(ctx, cx, cy - eyeH, cx, cy + eyeH * 0.15, [
        [0, "rgba(88,50,36,0.38)"],
        [1, "rgba(88,50,36,0)"],
      ]);
      ctx.fillRect(cx - eyeW * 1.3, cy - eyeH * 1.5, eyeW * 2.6, eyeH * 1.75);
      ctx.restore();

      // Upper lid: skin that slides down over the eye
      const lidY = cy - eyeH * openness + eyeH * 2.0 * openness * clamp(s.blink, 0, 1);
      ctx.save();
      eyePath(ctx, cx, cy, eyeW, eyeH * openness);
      ctx.clip();
      if (s.blink > 0.02) {
        const top = cy - eyeH * 2.4;
        ctx.beginPath();
        ctx.rect(cx - eyeW * 1.4, top, eyeW * 2.8, Math.max(0, lidY - top));
        ctx.fillStyle = linear(ctx, cx, top, cx, lidY, [
          [0, PALETTE.skin],
          [1, PALETTE.skinLight],
        ]);
        ctx.fill();
      }
      ctx.restore();

      // Lash line, following the lid edge
      const edgeY = clamp(lidY, cy - eyeH * openness * 0.95, cy + eyeH * openness * 1.05);
      ctx.save();
      ctx.strokeStyle = "rgba(38,23,18,0.92)";
      ctx.lineWidth = Math.max(1.6, 0.0072 * S);
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(cx - eyeW * 0.96, cy + eyeH * 0.06);
      ctx.quadraticCurveTo(cx - eyeW * 0.52, edgeY - eyeH * 0.42, cx + eyeW * 0.06, edgeY - eyeH * 0.26);
      ctx.quadraticCurveTo(cx + eyeW * 0.60, edgeY - eyeH * 0.16, cx + eyeW * 0.96, cy + eyeH * 0.08);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx + side * eyeW * 0.9, cy + eyeH * 0.05);
      ctx.quadraticCurveTo(cx + side * eyeW * 1.1, cy - eyeH * 0.16, cx + side * eyeW * 1.22, cy - eyeH * 0.30);
      ctx.stroke();
      ctx.restore();

      // Lower lid
      ctx.save();
      ctx.strokeStyle = "rgba(150,96,70,0.5)";
      ctx.lineWidth = Math.max(1, 0.0042 * S);
      ctx.beginPath();
      ctx.moveTo(cx - eyeW * 0.70, cy + eyeH * 0.74 * openness);
      ctx.quadraticCurveTo(cx, cy + eyeH * 1.04 * openness, cx + eyeW * 0.70, cy + eyeH * 0.70 * openness);
      ctx.stroke();
      ctx.restore();
    }
  }

  function drawBrows(ctx, S, s) {
    const W = S, H = S;
    const lift = clamp((s.browRaise || 0) * 0.018, -0.016, 0.030);
    for (const side of [-1, 1]) {
      let innerLift = lift;
      let arch = 0.62;
      if (s.emotion === "sad") {
        innerLift = lift + 0.011;
        arch = 0.22;
      } else if (s.emotion === "thinking") {
        innerLift = lift + (side < 0 ? 0.013 : -0.005);
        arch = 0.45;
      } else if (s.emotion === "surprised") {
        innerLift = lift + 0.009;
        arch = 0.9;
      }
      browPath(ctx, S, side, 0.356, innerLift, arch);
      ctx.fillStyle = linear(ctx, 0.5 * W, 0.34 * H, 0.5 * W, 0.375 * H, [
        [0, PALETTE.hairMid],
        [1, PALETTE.brow],
      ]);
      ctx.fill();
    }
  }

  function drawNose(ctx, S, s) {
    const W = S, H = S;
    ctx.save();
    ctx.strokeStyle = "rgba(176,116,84,0.42)";
    ctx.lineWidth = Math.max(1.4, 0.0085 * S);
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(0.506 * W, 0.462 * H);
    ctx.quadraticCurveTo(0.499 * W, 0.505 * H, 0.489 * W, 0.523 * H);
    ctx.stroke();

    ctx.strokeStyle = "rgba(255,238,216,0.5)";
    ctx.lineWidth = Math.max(1, 0.006 * S);
    ctx.beginPath();
    ctx.moveTo(0.494 * W, 0.514 * H);
    ctx.quadraticCurveTo(0.502 * W, 0.521 * H, 0.511 * W, 0.514 * H);
    ctx.stroke();

    ctx.fillStyle = "rgba(148,90,66,0.22)";
    for (const side of [-1, 1]) {
      ctx.beginPath();
      ctx.ellipse(0.5 * W + side * 0.019 * W, 0.531 * H, 0.0072 * W, 0.0045 * H, side * 0.4, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  /* The mouth: viseme shapes blended by openness, width and rounding. */
  function drawMouth(ctx, S, s) {
    const W = S, H = S;
    const open = clamp(s.mouthOpen, 0, 1);
    const wide = clamp(s.mouthWide, 0, 1);
    const round = clamp(s.mouthRound, 0, 1);
    const smile = clamp(s.smile, -1, 1);

    const cx = 0.5 * W;
    const cy = 0.588 * H;
    const halfW = W * (0.058 + 0.032 * wide) * (1 - 0.16 * round);
    const openH = H * (0.005 + 0.060 * open) * (1 - 0.16 * wide);
    const cornerLift = smile * 0.022 * H;
    const bow = 0.006 * H + 0.004 * H * (1 - open);

    const N = 24;
    const seam = [];
    const upperEdge = [];
    const lowerEdge = [];
    for (let i = 0; i <= N; i++) {
      const u = i / N;
      const x = cx - halfW + 2 * halfW * u;
      const arch = Math.sin(Math.PI * u);
      const corner = -cornerLift * (1 - arch);
      const seamY = cy + corner + smile * 0.006 * H * arch;
      seam.push([x, seamY]);
      upperEdge.push([x, seamY - (bow + 0.004 * H) * (0.55 + 0.45 * Math.sin(Math.PI * u * 2))]);
      lowerEdge.push([x, seamY + (0.019 * H + openH) * (0.35 + 0.65 * arch) + smile * 0.004 * H * arch]);
    }

    if (open > 0.04) {
      ctx.beginPath();
      ctx.moveTo(seam[0][0], seam[0][1]);
      for (let i = 1; i <= N; i++) ctx.lineTo(seam[i][0], seam[i][1] - 0.002 * H);
      for (let i = N; i >= 0; i--) {
        const [x, y] = seam[i];
        const arch = Math.sin((Math.PI * i) / N);
        ctx.lineTo(x, y + openH * (0.35 + 0.65 * arch));
      }
      ctx.closePath();
      ctx.fillStyle = linear(ctx, cx, cy - openH * 0.2, cx, cy + openH, [
        [0, "#36121a"],
        [1, PALETTE.mouthIn],
      ]);
      ctx.fill();

      ctx.save();
      ctx.clip();
      const teethH = Math.min(openH * 0.40, 0.018 * H);
      ctx.fillStyle = PALETTE.teeth;
      // Upper teeth: a band hanging from the top of the opening.
      ctx.beginPath();
      ctx.moveTo(cx - halfW * 0.86, cy - 0.012 * H);
      ctx.lineTo(cx + halfW * 0.86, cy - 0.012 * H);
      ctx.lineTo(cx + halfW * 0.86, cy + teethH * 0.35);
      ctx.quadraticCurveTo(cx, cy + teethH * 1.05, cx - halfW * 0.86, cy + teethH * 0.35);
      ctx.closePath();
      ctx.fill();
      if (open > 0.4) {
        ctx.beginPath();
        ctx.ellipse(cx, cy + openH * 0.86, halfW * 0.44, openH * 0.22, 0, 0, Math.PI * 2);
        ctx.fillStyle = PALETTE.tongue;
        ctx.fill();
      }
      ctx.restore();
    }

    ctx.beginPath();
    ctx.moveTo(upperEdge[0][0], upperEdge[0][1]);
    for (let i = 1; i <= N; i++) ctx.lineTo(upperEdge[i][0], upperEdge[i][1]);
    for (let i = N; i >= 0; i--) ctx.lineTo(seam[i][0], seam[i][1]);
    ctx.closePath();
    ctx.fillStyle = linear(ctx, cx, cy - bow * 2, cx, cy, [
      [0, PALETTE.lip],
      [1, PALETTE.lipDark],
    ]);
    ctx.fill();

    // The lower lip starts at the inside of the opening, so it never paints
    // over the mouth interior.
    ctx.beginPath();
    ctx.moveTo(seam[0][0], seam[0][1]);
    for (let i = 1; i <= N; i++) {
      const arch = Math.sin((Math.PI * i) / N);
      ctx.lineTo(seam[i][0], seam[i][1] + openH * (0.35 + 0.65 * arch));
    }
    for (let i = N; i >= 0; i--) ctx.lineTo(lowerEdge[i][0], lowerEdge[i][1]);
    ctx.closePath();
    ctx.fillStyle = linear(ctx, cx, cy, cx, cy + openH + 0.02 * H, [
      [0, PALETTE.lip],
      [1, PALETTE.lipLight],
    ]);
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(seam[0][0], seam[0][1]);
    for (let i = 1; i <= N; i++) ctx.lineTo(seam[i][0], seam[i][1]);
    ctx.strokeStyle = "rgba(96,42,50,0.85)";
    ctx.lineWidth = Math.max(1.2, 0.0045 * S);
    ctx.lineCap = "round";
    ctx.stroke();

    if (smile > 0.25) {
      ctx.save();
      ctx.strokeStyle = "rgba(168,106,84,0.5)";
      ctx.lineWidth = Math.max(1, 0.0035 * S);
      for (const side of [-1, 1]) {
        ctx.beginPath();
        ctx.moveTo(cx + side * halfW * 0.99, cy - cornerLift * 0.9);
        ctx.quadraticCurveTo(cx + side * halfW * 1.14, cy - cornerLift * 0.3 + 0.004 * H, cx + side * halfW * 1.10, cy + 0.014 * H);
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  function drawHairFront(ctx, S, s) {
    const W = S, H = S;
    const sway = (s.headX || 0) * 0.005 + (s.tilt || 0) * 0.18;

    // The cap is the skull ellipse clipped above the hairline, so the outer
    // edge always follows the head and never leaves a notch.
    ctx.save();
    ctx.beginPath();
    ctx.ellipse(0.5 * W, 0.40 * H, 0.256 * W, 0.305 * H, 0, 0, Math.PI * 2);
    ctx.clip();
    ctx.beginPath();
    ctx.moveTo(0.20 * W, 0.02 * H);
    ctx.lineTo(0.80 * W, 0.02 * H);
    ctx.lineTo(0.80 * W, 0.345 * H);
    // hairline, right to left: a side part with the fringe sweeping left
    ctx.bezierCurveTo(0.745 * W, 0.300 * H, 0.700 * W, 0.262 * H, 0.630 * W, 0.262 * H);
    ctx.bezierCurveTo(0.560 * W, 0.262 * H, 0.520 * W, 0.292 * H, 0.470 * W, 0.300 * H);
    ctx.bezierCurveTo(0.410 * W, 0.310 * H, 0.372 * W, 0.288 * H, 0.320 * W, 0.298 * H);
    ctx.bezierCurveTo(0.300 * W, 0.302 * H, 0.276 * W, 0.316 * H, 0.246 * W, 0.334 * H);
    ctx.bezierCurveTo(0.230 * W, 0.344 * H, 0.214 * W, 0.348 * H, 0.20 * W, 0.352 * H);
    ctx.closePath();
    ctx.fillStyle = linear(ctx, 0.28 * W, 0.10 * H, 0.76 * W, 0.40 * H, [
      [0, PALETTE.hairLight],
      [0.40, PALETTE.hairMid],
      [1, PALETTE.hairDark],
    ]);
    ctx.fill();
    ctx.restore();

    // Sideburns, in front of the ears
    for (const side of [-1, 1]) {
      const x = 0.5 * W + side * 0.243 * W;
      ctx.beginPath();
      ctx.moveTo(x - 0.011 * W, 0.330 * H);
      ctx.quadraticCurveTo(x + 0.002 * W, 0.322 * H, x + 0.013 * W, 0.332 * H);
      ctx.quadraticCurveTo(x + 0.010 * W, 0.392 * H, x + 0.001 * W, 0.418 * H);
      ctx.quadraticCurveTo(x - 0.009 * W, 0.390 * H, x - 0.011 * W, 0.330 * H);
      ctx.closePath();
      ctx.fillStyle = PALETTE.hairDark;
      ctx.fill();
    }

    // The fringe lock falling from the part across the right brow
    ctx.beginPath();
    ctx.moveTo(0.512 * W, 0.196 * H);
    ctx.bezierCurveTo(0.612 * W + sway * W, 0.196 * H, 0.700 * W, 0.244 * H, 0.722 * W, 0.318 * H);
    ctx.bezierCurveTo(0.706 * W, 0.352 * H, 0.672 * W, 0.348 * H, 0.652 * W, 0.320 * H);
    ctx.bezierCurveTo(0.620 * W, 0.272 * H, 0.560 * W, 0.250 * H, 0.504 * W, 0.240 * H);
    ctx.bezierCurveTo(0.482 * W, 0.226 * H, 0.490 * W, 0.204 * H, 0.512 * W, 0.196 * H);
    ctx.closePath();
    ctx.fillStyle = linear(ctx, 0.52 * W, 0.20 * H, 0.72 * W, 0.32 * H, [
      [0, PALETTE.hairMid],
      [1, PALETTE.hairDark],
    ]);
    ctx.fill();

    // Shine across the crown
    ctx.save();
    ctx.globalAlpha = 0.30;
    ctx.fillStyle = radial(ctx, 0.41 * W, 0.175 * H, 0.004 * S, 0.105 * S, [
      [0, PALETTE.hairShine],
      [1, "rgba(122,83,64,0)"],
    ]);
    ctx.beginPath();
    ctx.ellipse(0.41 * W, 0.175 * H, 0.125 * W, 0.038 * H, -0.18, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Strand texture that follows the sweep
    ctx.save();
    ctx.strokeStyle = "rgba(126,86,66,0.40)";
    ctx.lineWidth = Math.max(1.1, 0.0032 * S);
    ctx.lineCap = "round";
    const strands = [
      [0.330, 0.250, 0.292, 0.312],
      [0.392, 0.216, 0.330, 0.296],
      [0.462, 0.200, 0.392, 0.288],
    ];
    for (const [x0, y0, x1, y1] of strands) {
      ctx.beginPath();
      ctx.moveTo(x0 * W, y0 * H);
      ctx.quadraticCurveTo((x0 + 0.024) * W, (y0 + 0.05) * H, x1 * W, y1 * H);
      ctx.stroke();
    }
    ctx.restore();
  }

  return { draw: draw, PALETTE: PALETTE, EMOTION_COLOR: EMOTION_COLOR };
});
