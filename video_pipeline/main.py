#!/usr/bin/env python3
"""
Noventa Video Production Pipeline
Match Analysis Reel — Egypt vs New Zealand, World Cup 2026

How it works:
  1. Removes the background from each face video (1.mp4 – 9.mp4)
  2. Composites your face onto the right background (image or screen-recording)
  3. Adds Noventa-styled Arabic/English captions
  4. Concatenates all segments and appends the logo end-card
  5. Exports a 9:16 MP4 ready for Reels / TikTok

Run:
  pip install -r requirements.txt
  python main.py
"""

import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
from rembg import remove, new_session
from moviepy.editor import (
    VideoFileClip, ImageClip, VideoClip,
    concatenate_videoclips, AudioFileClip,
)
from moviepy.video.fx.fadein import fadein
from moviepy.video.fx.fadeout import fadeout

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    ARABIC_OK = True
except ImportError:
    ARABIC_OK = False
    print("[warn] arabic_reshaper / python-bidi not found — install them for correct Arabic text.")

# ──────────────────────────────────────────────
# CONFIGURATION  ← edit these paths
# ──────────────────────────────────────────────

FACE_DIR        = r"C:\Users\a.nader\Downloads"          # folder with 1.mp4 … 9.mp4
SCREEN_REC      = r"C:\Users\a.nader\Videos\ScreenRec_260621_43819.mp4"

_HERE           = os.path.dirname(os.path.abspath(__file__))
ASSETS          = os.path.join(_HERE, "assets")
OUTPUT_FILE     = os.path.join(_HERE, "output", "noventa_reel.mp4")

MATCH_CARD      = os.path.join(ASSETS, "match_card.png")      # Egypt vs NZ card
CSV_SHOT        = os.path.join(ASSETS, "csv_screenshot.png")  # CSV file list
LOGO            = os.path.join(ASSETS, "logo.png")            # Noventa logo

# ──────────────────────────────────────────────
# VIDEO SPECS
# ──────────────────────────────────────────────

W, H  = 1080, 1920   # 9:16 portrait
FPS   = 30

# ──────────────────────────────────────────────
# NOVENTA BRAND
# ──────────────────────────────────────────────

RED      = (220,  38,  38)
DARK_RED = (139,   0,   0)
CREAM    = (248, 244, 235)
DARK     = ( 22,  22,  22)
GOLD     = (201, 151,  63)

# ──────────────────────────────────────────────
# TIMELINE
# Each row: (face_video_num, bg_type, bg_key, duration_s, caption, is_arabic)
#   bg_type  → "image"  : composite face on a static screenshot
#             → "screen" : show screen-recording + face PiP
# ──────────────────────────────────────────────

TIMELINE = [
    # num  bg_type   bg_key         dur   caption                            arabic
    (  1, "image",  "match_card",  4.0,  "58% — إزاي طلعت؟",               True  ),  # Hook
    (  2, "image",  "csv_shot",    5.0,  "الداتا — آخر ٥ ماتشات",           True  ),  # Beat 1 intro
    (  3, "screen", None,          6.0,  "الفورمة + المواجهات + الترتيب",    True  ),  # Beat 1 CSV screen
    (  4, "screen", None,          5.0,  "وزن لكل عامل ← رقم قوة",          True  ),  # Beat 2 weights
    (  5, "screen", None,          5.0,  "رقم القوة ← نسبة الكسب",           True  ),  # Beat 2 logistic
    (  6, "screen", None,          4.0,  "نشغّل الكود…",                    True  ),  # Payoff run
    (  7, "image",  "match_card",  4.0,  "🇪🇬 58%  ✖  25%  🇳🇿 17%",       False ),  # Payoff result
    (  8, "image",  "match_card",  3.0,  "إحنا في نوفينتا بنحلّل بالداتا",   True  ),  # CTA line 1
    (  9, "image",  "match_card",  3.0,  "PERFORM · ANALYZE · DOMINATE",    False ),  # CTA tagline
]

# Screen-recording sub-clips used by the four "screen" segments (in order)
SCREEN_CUTS = [
    (0.0,  6.0),   # CSV view
    (6.0, 11.0),   # Code weights
    (11.0, 16.0),  # Strength + logistic
    (16.0, 20.0),  # Terminal run
]

BG_MAP = {
    "match_card": MATCH_CARD,
    "csv_shot":   CSV_SHOT,
}

# ──────────────────────────────────────────────
# ARABIC HELPER
# ──────────────────────────────────────────────

def ar(text):
    if ARABIC_OK:
        try:
            return get_display(arabic_reshaper.reshape(text))
        except Exception:
            pass
    return text

# ──────────────────────────────────────────────
# BACKGROUND REMOVAL
# ──────────────────────────────────────────────

_SESSION = None

def _session():
    global _SESSION
    if _SESSION is None:
        print("  Loading rembg model (u2net_human_seg) — first run only…")
        _SESSION = new_session("u2net_human_seg")
    return _SESSION

def strip_bg(video_path, max_secs=None):
    """
    Read every frame of video_path, remove its background,
    return (list[PIL RGBA], source_fps).
    """
    cap   = cv2.VideoCapture(video_path)
    fps_v = cap.get(cv2.CAP_PROP_FPS) or FPS
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = int(max_secs * fps_v) if max_secs else total
    sess  = _session()

    frames, idx = [], 0
    print(f"  strip_bg: {os.path.basename(video_path)} — {min(limit, total)} frames", flush=True)
    while idx < limit:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb    = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = remove(Image.fromarray(rgb).convert("RGBA"), session=sess)
        frames.append(result)
        if idx % fps_v == 0:
            print(f"    {idx}/{min(limit, total)}", end="\r", flush=True)
        idx += 1
    cap.release()
    print()
    return frames, fps_v

# ──────────────────────────────────────────────
# IMAGE UTILITIES
# ──────────────────────────────────────────────

def load_bg(path):
    """Load PNG/JPG, resize to cover W×H, add slight dark vignette."""
    img = Image.open(path).convert("RGBA")
    iw, ih = img.size
    scale  = max(W / iw, H / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    img    = img.resize((nw, nh), Image.LANCZOS)
    l, t   = (nw - W) // 2, (nh - H) // 2
    img    = img.crop((l, t, l + W, t + H))

    # dark gradient from top — keeps caption readable
    grad = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d    = ImageDraw.Draw(grad)
    for y in range(H):
        alpha = int(160 * (1 - y / H) ** 0.5)
        d.line([(0, y), (W, y)], fill=(0, 0, 0, alpha))
    return Image.alpha_composite(img, grad)

def composite_face(bg, face_frame, width_frac=0.58, pos="bottom-center"):
    """Paste background-removed face frame onto bg (both PIL RGBA)."""
    out = bg.copy()
    fw  = int(W * width_frac)
    asp = face_frame.height / max(face_frame.width, 1)
    fh  = int(fw * asp)

    # cap at 65 % of frame height
    if fh > H * 0.65:
        fh = int(H * 0.65)
        fw = int(fh / asp)

    face = face_frame.resize((fw, fh), Image.LANCZOS)

    if pos == "bottom-center":
        x, y = (W - fw) // 2, H - fh - 8
    elif pos == "bottom-left":
        x, y = 16, H - fh - 8
    elif pos == "bottom-right":
        x, y = W - fw - 16, H - fh - 8
    elif pos == "pip":          # small picture-in-picture
        face = face_frame.resize((int(W * 0.32), int(W * 0.32 * asp)), Image.LANCZOS)
        x, y = W - face.width - 24, H - face.height - 24
    else:
        x, y = (W - fw) // 2, H - fh - 8

    out.paste(face, (x, y), face)
    return out

def _font(size):
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()

def caption(img, text, pos="top", size=54, color=CREAM, bg=DARK_RED, arabic=False):
    """Draw a Noventa-styled pill-shaped caption bar onto img (PIL RGBA)."""
    if arabic:
        text = ar(text)
    draw  = ImageDraw.Draw(img)
    font  = _font(size)
    bbox  = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    px, py = 32, 14

    bw = tw + px * 2
    bh = th + py * 2

    if pos == "top":
        bx, by = (W - bw) // 2, 72
    elif pos == "bottom":
        bx, by = (W - bw) // 2, H - bh - 72
    elif pos == "upper-third":
        bx, by = (W - bw) // 2, H // 4 - bh // 2
    else:
        bx, by = (W - bw) // 2, 72

    # pill background
    draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=bh // 2, fill=bg)
    draw.text((bx + px - bbox[0], by + py - bbox[1]), text, font=font, fill=color)
    return img

# ──────────────────────────────────────────────
# SEGMENT BUILDERS
# ──────────────────────────────────────────────

def _audio(video_path, tmp_wav):
    """Extract audio to wav; return path or None."""
    try:
        vc = VideoFileClip(video_path)
        if vc.audio:
            vc.audio.write_audiofile(tmp_wav, logger=None)
            vc.close()
            return tmp_wav
        vc.close()
    except Exception as e:
        print(f"  [audio] {e}")
    return None


def seg_face_on_image(face_path, bg_path, dur, cap_text, cap_arabic):
    """Full-screen background image with face composited in the lower half."""
    print(f"  → face-on-image  [{cap_text[:30]}]")
    frames, src_fps = strip_bg(face_path, max_secs=dur)
    bg              = load_bg(bg_path)
    wav             = _audio(face_path, face_path + ".tmp.wav")

    def make(t):
        fidx = min(int(t * src_fps), len(frames) - 1)
        out  = composite_face(bg, frames[fidx], width_frac=0.58, pos="bottom-center")
        out  = caption(out, cap_text, pos="top", arabic=cap_arabic)
        return np.array(out.convert("RGB"))

    clip = VideoClip(make, duration=dur).set_fps(FPS)
    if wav and os.path.exists(wav):
        clip = clip.set_audio(AudioFileClip(wav).subclip(0, min(dur, AudioFileClip(wav).duration)))
    return clip, wav


def seg_screen_pip(face_path, screen_path, s_start, s_end, dur, cap_text, cap_arabic):
    """Screen recording fills the frame; face appears as a PiP in the corner."""
    print(f"  → screen-pip     [{cap_text[:30]}]")
    frames, src_fps = strip_bg(face_path, max_secs=dur)
    wav             = _audio(face_path, face_path + ".tmp.wav")
    s_clip          = VideoFileClip(screen_path).subclip(s_start, s_end)

    def make(t):
        st      = min(t, s_clip.duration - 1 / FPS)
        s_frame = Image.fromarray(s_clip.get_frame(st)).convert("RGBA")

        # scale screen to fill W×H
        sw, sh = s_frame.size
        scale  = max(W / sw, H / sh)
        s_frame = s_frame.resize((int(sw * scale), int(sh * scale)), Image.LANCZOS)
        l2, t2  = (s_frame.width - W) // 2, (s_frame.height - H) // 2
        s_frame = s_frame.crop((l2, t2, l2 + W, t2 + H))

        # subtle dark overlay so text stays readable
        ov     = Image.new("RGBA", (W, H), (0, 0, 0, 80))
        s_frame = Image.alpha_composite(s_frame, ov)

        fidx    = min(int(t * src_fps), len(frames) - 1)
        out     = composite_face(s_frame, frames[fidx], pos="pip")
        out     = caption(out, cap_text, pos="top", arabic=cap_arabic)
        return np.array(out.convert("RGB"))

    clip = VideoClip(make, duration=dur).set_fps(FPS)
    if wav and os.path.exists(wav):
        clip = clip.set_audio(AudioFileClip(wav).subclip(0, min(dur, AudioFileClip(wav).duration)))
    s_clip.close()
    return clip, wav


def seg_endcard(duration=3.5):
    """Logo + tagline end-card with fade in/out."""
    print("  → end-card")
    bg   = Image.new("RGBA", (W, H), DARK)
    logo = Image.open(LOGO).convert("RGBA")
    ls   = int(W * 0.52)
    logo = logo.resize((ls, ls), Image.LANCZOS)
    lx   = (W - ls) // 2
    ly   = (H - ls) // 2 - 60
    bg.paste(logo, (lx, ly), logo)

    bg = caption(bg, "NOVENTA",                  pos="upper-third", size=90,  color=RED,   bg=DARK)
    bg = caption(bg, "PERFORM · ANALYZE · DOMINATE", pos="bottom",  size=46,  color=CREAM, bg=DARK_RED)

    frame = np.array(bg.convert("RGB"))
    clip  = ImageClip(frame, duration=duration).set_fps(FPS)
    clip  = fadein(clip, 0.6)
    clip  = fadeout(clip, 0.6)
    return clip

# ──────────────────────────────────────────────
# VALIDATE
# ──────────────────────────────────────────────

def validate():
    missing = []
    for i in range(1, 10):
        p = os.path.join(FACE_DIR, f"{i}.mp4")
        if not os.path.exists(p):
            missing.append(p)
    for p in (SCREEN_REC, MATCH_CARD, CSV_SHOT, LOGO):
        if not os.path.exists(p):
            missing.append(p)
    return missing

# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────

def main():
    print("=" * 56)
    print("  NOVENTA REEL PIPELINE — Egypt vs New Zealand 2026")
    print("=" * 56)

    bad = validate()
    if bad:
        print("\n[ERROR] Missing files:")
        for f in bad:
            print(f"  ✗  {f}")
        print("\nFix the paths at the top of main.py and retry.")
        sys.exit(1)
    print("  ✓  All input files found\n")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    clips     = []
    tmp_wavs  = []
    screen_i  = 0            # index into SCREEN_CUTS

    for idx, (vid_num, bg_type, bg_key, dur, cap_text, cap_ar) in enumerate(TIMELINE):
        face_path = os.path.join(FACE_DIR, f"{vid_num}.mp4")
        print(f"\n[{idx+1}/{len(TIMELINE)}] video {vid_num} | {bg_type} | {dur}s")

        if bg_type == "image":
            clip, wav = seg_face_on_image(
                face_path, BG_MAP[bg_key], dur, cap_text, cap_ar
            )
        else:  # "screen"
            s, e = SCREEN_CUTS[screen_i]
            screen_i += 1
            actual_dur = min(dur, e - s)
            clip, wav  = seg_screen_pip(
                face_path, SCREEN_REC, s, e, actual_dur, cap_text, cap_ar
            )

        clips.append(clip)
        if wav:
            tmp_wavs.append(wav)

    # end card
    print(f"\n[{len(TIMELINE)+1}/{len(TIMELINE)+1}] end-card")
    clips.append(seg_endcard(duration=3.5))

    print("\nConcatenating clips…")
    final = concatenate_videoclips(clips, method="compose")

    print(f"Rendering → {OUTPUT_FILE}  ({final.duration:.1f}s)")
    final.write_videofile(
        OUTPUT_FILE,
        fps=FPS,
        codec="libx264",
        audio_codec="aac",
        bitrate="8000k",
        audio_bitrate="192k",
        threads=os.cpu_count() or 4,
        logger="bar",
    )

    # cleanup temp wavs
    for w in tmp_wavs:
        try:
            os.remove(w)
        except Exception:
            pass

    print(f"\n✓  Done!  →  {OUTPUT_FILE}")
    print(f"   {W}×{H} · {FPS} fps · {final.duration:.1f}s total")


if __name__ == "__main__":
    main()
