"""The animated face.

A parametric 2D face drawn with Pillow: eyes that blink, brows and mouth that
carry an emotion, and a mouth whose opening and shape come straight from the
speech waveform. It is rendered at a supersampled resolution and downscaled for
anti-aliasing, and it is the same renderer in the browser (streamed as JPEG
frames) and in the demo video, so what you see is what was tested.

The face is deliberately drawn rather than modelled: no GPU, no 3D mesh, it
renders in roughly 10-20 ms on one CPU core.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import FaceConfig

SKIN = (243, 203, 169, 255)
SKIN_SHADE = (214, 167, 133, 255)
SKIN_LIGHT = (255, 223, 197, 255)
HAIR = (40, 30, 24, 255)
HAIR_LIGHT = (62, 46, 34, 255)
BROW = (52, 38, 28, 255)
SCLERA = (253, 252, 248, 255)
IRIS = (104, 72, 50, 255)
IRIS_DARK = (72, 48, 33, 255)
PUPIL = (24, 17, 14, 255)
LIPS = (183, 99, 106, 255)
MOUTH = (72, 33, 40, 255)
TEETH = (255, 250, 242, 255)
TONGUE = (200, 105, 110, 255)
NECK = (228, 183, 148, 255)
SHOULDER = (44, 57, 85, 255)
SHOULDER_LIGHT = (58, 74, 108, 255)
COLLAR = (74, 92, 130, 255)

ACCENTS: Dict[str, Tuple[int, int, int]] = {
    "neutral": (90, 209, 200),
    "happy": (255, 180, 84),
    "thinking": (122, 162, 255),
    "surprised": (255, 209, 102),
    "sad": (143, 163, 200),
}

# Per-emotion face targets: (brow_raise, smile, eye_open, mouth_wide, gaze_y)
EMOTION_PRESETS: Dict[str, Tuple[float, float, float, float, float]] = {
    "neutral": (0.0, 0.15, 1.0, 0.5, 0.0),
    "happy": (0.20, 0.85, 1.0, 0.55, 0.0),
    "thinking": (0.40, -0.10, 0.90, 0.45, -0.60),
    "surprised": (0.80, 0.05, 1.30, 0.35, 0.0),
    "sad": (-0.40, -0.80, 0.82, 0.45, 0.40),
}


@dataclass
class FaceParams:
    emotion: str = "neutral"
    mouth_open: float = 0.0
    mouth_wide: float = 0.5
    mouth_round: float = 0.5
    blink: float = 0.0
    eye_open: float = 1.0
    brow_raise: float = 0.0
    smile: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    head_x: float = 0.0
    head_y: float = 0.0
    glow: float = 0.0
    status: str = "idle"
    hud_text: str = ""
    accent: Optional[Tuple[int, int, int]] = None


def _font(size: int) -> ImageFont.ImageFont:
    candidates: List[str] = []
    try:
        import matplotlib

        base = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
        candidates += [str(base / "DejaVuSans.ttf"), str(base / "DejaVuSans-Bold.ttf")]
    except Exception:
        pass
    candidates += [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10
    except TypeError:
        return ImageFont.load_default()


class FaceRenderer:
    def __init__(self, config: Optional[FaceConfig] = None):
        self.config = config or FaceConfig()
        self.width = self.config.width
        self.height = self.config.height
        self.scale = max(1, self.config.supersample)
        self.W = self.width * self.scale
        self.H = self.height * self.scale
        self._body: Optional[Image.Image] = None
        self._head: Optional[Image.Image] = None
        self._font_status = _font(max(10, int(self.H * 0.020)))
        self._font_small = _font(max(8, int(self.H * 0.015)))
        self._pill_cache: Dict[str, Tuple[Image.Image, Tuple[int, int]]] = {}

    # -- geometry helpers ------------------------------------------------
    def _pt(self, u: float, v: float) -> Tuple[float, float]:
        return (u * self.W, v * self.H)

    def _box(self, u0: float, v0: float, u1: float, v1: float) -> List[float]:
        return [u0 * self.W, v0 * self.H, u1 * self.W, v1 * self.H]

    # -- static layers ---------------------------------------------------
    def _build_layers(self) -> None:
        W, H = self.W, self.H
        top = np.array([15, 22, 38], dtype=np.float32)
        bottom = np.array([31, 43, 66], dtype=np.float32)
        ramp = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        column = top[None, :] * (1 - ramp) + bottom[None, :] * ramp
        bg = np.repeat(column[:, None, :], W, axis=1)

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = W * 0.5, H * 0.44
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (W * 0.60)
        halo = np.clip(1.0 - dist, 0.0, 1.0) ** 2.0
        bg += np.array([38, 54, 88], dtype=np.float32)[None, None, :] * halo[..., None]
        body = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
        draw = ImageDraw.Draw(body, "RGBA")

        # Shoulders: wide and mostly off-canvas, so it reads as a body.
        draw.ellipse(self._box(-0.18, 0.86, 1.18, 1.55), fill=SHOULDER)
        draw.ellipse(self._box(0.20, 0.94, 0.80, 1.50), fill=SHOULDER_LIGHT)
        draw.arc(self._box(0.28, 0.86, 0.72, 1.06), start=200, end=340, fill=COLLAR, width=max(2, int(W * 0.005)))

        # Neck, behind the head.
        draw.rounded_rectangle(self._box(0.424, 0.63, 0.576, 0.88), radius=int(W * 0.04), fill=NECK)
        neck_shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(neck_shadow).ellipse(self._box(0.42, 0.62, 0.58, 0.72), fill=(0, 0, 0, 70))
        neck_shadow = neck_shadow.filter(ImageFilter.GaussianBlur(radius=W * 0.018))
        body.alpha_composite(neck_shadow)

        # Head drop shadow on the background.
        shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(shadow).ellipse(self._box(0.27, 0.235, 0.73, 0.735), fill=(0, 0, 0, 85))
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=W * 0.022))
        body.alpha_composite(shadow)
        self._body = body

        # Head layer, transparent so it can bob without dragging the body.
        head = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        hd = ImageDraw.Draw(head, "RGBA")
        for side in (-1, 1):
            ex = 0.5 + side * 0.196
            hd.ellipse(self._box(ex - 0.026, 0.425, ex + 0.026, 0.525), fill=SKIN_SHADE)
            hd.ellipse(self._box(ex - 0.014, 0.445, ex + 0.014, 0.505), fill=(196, 146, 116, 255))
        hd.ellipse(self._box(0.298, 0.222, 0.702, 0.722), fill=SKIN)

        # Cheek and forehead light.
        light = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ld = ImageDraw.Draw(light)
        ld.ellipse(self._box(0.33, 0.26, 0.58, 0.50), fill=SKIN_LIGHT)
        light = light.filter(ImageFilter.GaussianBlur(radius=W * 0.045))
        head.alpha_composite(Image.composite(light, Image.new("RGBA", (W, H), (0, 0, 0, 0)), head.split()[3]))

        # Hair: the top of the skull, cut by a hairline that dips at the temples.
        hair_mask = Image.new("L", (W, H), 0)
        hm = ImageDraw.Draw(hair_mask)
        hm.ellipse(self._box(0.288, 0.198, 0.712, 0.700), fill=255)
        cut = [(0.24 * W, 0.30 * H)]
        for i in range(41):
            u = i / 40.0
            x = 0.24 + 0.52 * u
            y = 0.300 + 0.048 * (1.0 - math.sin(math.pi * u) ** 0.7)
            cut.append((x * W, y * H))
        cut.append((0.76 * W, 0.30 * H))
        cut.append((0.76 * W, 0.86 * H))
        cut.append((0.24 * W, 0.86 * H))
        hm.polygon(cut, fill=0)
        hair = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        hair.paste(Image.new("RGBA", (W, H), HAIR), (0, 0), hair_mask)
        highlight = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(highlight).ellipse(self._box(0.35, 0.232, 0.56, 0.295), fill=(HAIR_LIGHT[0], HAIR_LIGHT[1], HAIR_LIGHT[2], 130))
        highlight = highlight.filter(ImageFilter.GaussianBlur(radius=W * 0.018))
        highlight.putalpha(Image.composite(highlight.split()[3], Image.new("L", (W, H), 0), hair_mask))
        hair.alpha_composite(highlight)
        head.alpha_composite(hair)

        # Nose
        nose_w = max(2, int(W * 0.010))
        hd.line([self._pt(0.505, 0.505), self._pt(0.494, 0.578)], fill=SKIN_SHADE, width=nose_w)
        hd.arc(self._box(0.470, 0.556, 0.520, 0.590), start=15, end=150, fill=SKIN_SHADE, width=nose_w)

        # A soft shadow on the right side of the face for depth.
        shade = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(shade).ellipse(self._box(0.58, 0.26, 0.78, 0.72), fill=(120, 80, 55, 45))
        shade = shade.filter(ImageFilter.GaussianBlur(radius=W * 0.035))
        head.alpha_composite(Image.composite(shade, Image.new("RGBA", (W, H), (0, 0, 0, 0)), head.split()[3]))
        self._head = head

    # -- dynamic pieces --------------------------------------------------
    def _eye_tile(self, p: FaceParams, eye_open: float) -> Image.Image:
        """One eye on its own transparent tile, so a blink can squeeze it shut."""
        W, H = self.W, self.H
        tw = int(W * 0.150)
        th = int(H * 0.120)
        tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        draw = ImageDraw.Draw(tile, "RGBA")
        cx, cy = tw / 2.0, th / 2.0
        half_w = tw * 0.34
        half_h = th * 0.235 * eye_open
        draw.ellipse([cx - half_w, cy - half_h, cx + half_w, cy + half_h], fill=SCLERA)
        iris_r = min(half_h * 1.02, half_w * 0.44)
        ix = cx + p.gaze_x * half_w * 0.32
        iy = cy + p.gaze_y * half_h * 0.40
        draw.ellipse([ix - iris_r, iy - iris_r, ix + iris_r, iy + iris_r], fill=IRIS)
        draw.ellipse([ix - iris_r * 0.80, iy - iris_r * 0.80, ix + iris_r * 0.80, iy + iris_r * 0.80], fill=IRIS_DARK)
        pupil_r = iris_r * 0.42
        draw.ellipse([ix - pupil_r, iy - pupil_r, ix + pupil_r, iy + pupil_r], fill=PUPIL)
        hi_r = iris_r * 0.26
        draw.ellipse(
            [ix - iris_r * 0.40 - hi_r, iy - iris_r * 0.44 - hi_r, ix - iris_r * 0.40 + hi_r, iy - iris_r * 0.44 + hi_r],
            fill=(255, 255, 255, 240),
        )
        draw.line(
            [
                (cx - half_w, cy - half_h * 0.55),
                (cx - half_w * 0.35, cy - half_h * 0.98),
                (cx + half_w * 0.35, cy - half_h * 0.92),
                (cx + half_w, cy - half_h * 0.5),
            ],
            fill=BROW,
            width=max(2, int(W * 0.0055)),
            joint="curve",
        )
        return tile

    def _draw_eye(self, frame: Image.Image, cx: float, cy: float, p: FaceParams, eye_open: float) -> None:
        W = self.W
        tile = self._eye_tile(p, eye_open)
        tw, th = tile.size
        if p.blink > 0.9:
            draw = ImageDraw.Draw(frame, "RGBA")
            draw.line(
                [(cx - tw * 0.30, cy), (cx, cy + th * 0.06), (cx + tw * 0.30, cy)],
                fill=BROW,
                width=max(2, int(W * 0.006)),
                joint="curve",
            )
            return
        if p.blink > 0.02:
            squeezed = max(3, int(th * (1.0 - 0.94 * p.blink)))
            tile = tile.resize((tw, squeezed), Image.BILINEAR)
            th = squeezed
        frame.alpha_composite(tile, (int(cx - tw / 2), int(cy - th / 2)))

    def _draw_brow(self, draw: ImageDraw.ImageDraw, cx: float, cy: float, side: int, p: FaceParams, lift: float) -> None:
        W = self.W
        half = 0.046 * W
        inner = lift
        outer = lift * 0.6
        if p.emotion == "sad":
            inner = lift - 0.014 * self.H
            outer = lift + 0.004 * self.H
        elif p.emotion == "thinking":
            inner = lift * (1.3 if side < 0 else 0.5)
        points = [
            (cx - side * half, cy - inner * 0.35 + 0.004 * self.H),
            (cx - side * half * 0.45, cy - inner - 0.006 * self.H),
            (cx + side * half * 0.25, cy - outer - 0.004 * self.H),
            (cx + side * half, cy - outer * 0.45 + 0.003 * self.H),
        ]
        draw.line(points, fill=BROW, width=max(3, int(W * 0.010)), joint="curve")

    def _draw_mouth(self, draw: ImageDraw.ImageDraw, p: FaceParams, dx: int, dy: int) -> None:
        W, H = self.W, self.H
        cx, cy = 0.5 * W + dx, 0.638 * H + dy
        openness = float(np.clip(p.mouth_open, 0.0, 1.0))
        wide = float(np.clip(p.mouth_wide, 0.0, 1.0))
        roundness = float(np.clip(p.mouth_round, 0.0, 1.0))
        half_w = W * (0.038 + 0.028 * wide)
        open_h = H * (0.003 + 0.062 * openness)
        smile = float(np.clip(p.smile, -1.0, 1.0))
        corner = -smile * 0.024 * H

        top_bulge = (-smile * 0.008 * H) + 0.003 * H
        bottom_bulge = (smile * 0.013 * H) + open_h * (0.30 + 0.30 * roundness)

        steps = 20
        top_points = []
        bottom_points = []
        for i in range(steps + 1):
            u = i / steps
            x = cx - half_w + 2 * half_w * u
            arch = math.sin(math.pi * u)
            corner_offset = corner * (1 - abs(2 * u - 1))
            top_points.append((x, cy + corner_offset - top_bulge * arch))
            bottom_points.append((x, cy + corner_offset + bottom_bulge * arch))

        outline = top_points + list(reversed(bottom_points))
        draw.polygon(outline, fill=MOUTH)

        if open_h > 0.014 * H:
            inset = half_w * 0.30
            teeth_h = min(open_h * 0.32, 0.013 * H)
            teeth_top = cy + corner * 0.4 - top_bulge * 0.5
            draw.rounded_rectangle(
                [cx - half_w + inset, teeth_top, cx + half_w - inset, teeth_top + teeth_h],
                radius=int(teeth_h * 0.45),
                fill=TEETH,
            )
        if openness > 0.5:
            tongue_w = half_w * 0.52
            ty = cy + bottom_bulge * 0.60
            draw.ellipse([cx - tongue_w, ty - open_h * 0.20, cx + tongue_w, ty + open_h * 0.30], fill=TONGUE)
        draw.line(outline + [outline[0]], fill=LIPS, width=max(2, int(W * 0.0065)), joint="curve")
        if smile > 0.45:
            for side in (-1, 1):
                ex = cx + side * half_w
                draw.arc(
                    [ex - W * 0.018, cy - H * 0.006, ex + W * 0.018, cy + H * 0.028],
                    start=200 if side < 0 else 280,
                    end=340 if side < 0 else 60,
                    fill=SKIN_SHADE,
                    width=max(2, int(W * 0.0035)),
                )

    # -- render ----------------------------------------------------------
    def render_pil(self, params: FaceParams) -> Image.Image:
        if self._body is None or self._head is None:
            self._build_layers()
        assert self._body is not None and self._head is not None
        W, H = self.W, self.H
        emotion = params.emotion if params.emotion in EMOTION_PRESETS else "neutral"
        brow_target, smile_target, eye_target, wide_target, gaze_target = EMOTION_PRESETS[emotion]
        brow_raise = (brow_target + params.brow_raise) * H * 0.02
        smile = float(np.clip(smile_target + params.smile, -1.0, 1.0))
        eye_open = float(np.clip(eye_target * params.eye_open, 0.10, 1.5))
        gaze_y = float(np.clip(gaze_target + params.gaze_y, -1.0, 1.0))
        accent = params.accent or ACCENTS.get(emotion, ACCENTS["neutral"])

        frame = self._body.copy()
        dx = int(round(params.head_x * W * 0.010))
        dy = int(round(params.head_y * H * 0.010))
        frame.paste(self._head, (dx, dy), self._head)

        draw = ImageDraw.Draw(frame, "RGBA")

        # Speaking ring: crisp, two strokes, brightness follows the voice.
        if params.glow > 0.03:
            radius = 0.305 * W
            alpha = int(95 * min(1.0, params.glow))
            cx, cy = W * 0.5, H * 0.45
            draw.ellipse(
                [cx - radius, cy - radius, cx + radius, cy + radius],
                outline=accent + (alpha,),
                width=max(2, int(W * 0.008)),
            )
            draw.ellipse(
                [cx - radius * 1.035, cy - radius * 1.035, cx + radius * 1.035, cy + radius * 1.035],
                outline=accent + (max(20, alpha // 3),),
                width=max(1, int(W * 0.003)),
            )

        if smile > 0.5:
            alpha = int(70 * min(1.0, (smile - 0.5) * 2))
            for side in (-1, 1):
                bx = 0.5 * W + side * 0.118 * W + dx
                by = 0.575 * H + dy
                draw.ellipse(
                    [bx - 0.038 * W, by - 0.016 * H, bx + 0.038 * W, by + 0.016 * H],
                    fill=(228, 126, 126, alpha),
                )

        for side in (-1, 1):
            ex = 0.5 * W + side * 0.082 * W + dx
            ey = 0.452 * H + dy
            self._draw_eye(frame, ex, ey, params, eye_open)
            self._draw_brow(draw, ex, ey - 0.050 * H, side, params, brow_raise)

        mouth_params = FaceParams(
            emotion=emotion,
            mouth_open=params.mouth_open,
            mouth_wide=params.mouth_wide * 0.35 + wide_target * 0.65,
            mouth_round=params.mouth_round,
            smile=smile,
        )
        self._draw_mouth(draw, mouth_params, dx, dy)

        if self.config.show_hud:
            self._draw_hud(frame, params, accent)

        return frame.resize((self.width, self.height), Image.BOX).convert("RGB")

    def _draw_hud(self, frame: Image.Image, params: FaceParams, accent: Tuple[int, int, int]) -> None:
        draw = ImageDraw.Draw(frame, "RGBA")
        W, H = self.W, self.H
        label = (params.status or "idle").upper()
        key = f"{label}|{accent}"
        if key not in self._pill_cache:
            pad = int(W * 0.012)
            bbox = draw.textbbox((0, 0), label, font=self._font_status)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            pill = Image.new("RGBA", (tw + pad * 3 + th, th + pad * 2), (0, 0, 0, 0))
            pd = ImageDraw.Draw(pill)
            pd.rounded_rectangle(
                [0, 0, pill.width - 1, pill.height - 1],
                radius=pill.height // 2,
                fill=(0, 0, 0, 120),
                outline=accent + (210,),
                width=max(1, int(W * 0.0025)),
            )
            dot = pill.height * 0.34
            pd.ellipse([pad, (pill.height - dot) / 2, pad + dot, (pill.height + dot) / 2], fill=accent + (255,))
            pd.text((pad * 2 + dot, pad * 0.6), label, font=self._font_status, fill=(240, 244, 250, 235))
            self._pill_cache[key] = (pill, (int(W * 0.035), int(H * 0.035)))
        pill, position = self._pill_cache[key]
        frame.alpha_composite(pill, position)
        if params.hud_text:
            bbox = draw.textbbox((0, 0), params.hud_text, font=self._font_small)
            tw2 = bbox[2] - bbox[0]
            draw.text(
                (W * 0.5 - tw2 / 2, H * 0.935),
                params.hud_text,
                font=self._font_small,
                fill=(206, 217, 233, 225),
            )

    def render(self, params: FaceParams) -> np.ndarray:
        return np.asarray(self.render_pil(params), dtype=np.uint8)

    def to_jpeg(self, params: FaceParams, quality: int = 78) -> bytes:
        image = self.render_pil(params)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=False)
        return buffer.getvalue()
