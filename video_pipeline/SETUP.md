# Noventa Reel Pipeline — Setup & Run

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

> Tip: use a virtual environment:
> ```bash
> python -m venv venv
> venv\Scripts\activate      # Windows
> pip install -r requirements.txt
> ```

## 2. Place your assets

Copy these files into `video_pipeline/assets/`:

| Filename | What to save there |
|----------|--------------------|
| `match_card.png` | Egypt vs NZ match-card screenshot |
| `csv_screenshot.png` | CSV file-list screenshot |
| `logo.png` | Noventa logo PNG |

## 3. Confirm your video paths

Open `main.py` and check the top of the file:

```python
FACE_DIR   = r"C:\Users\a.nader\Downloads"          # 1.mp4 … 9.mp4 live here
SCREEN_REC = r"C:\Users\a.nader\Videos\ScreenRec_260621_43819.mp4"
```

Adjust if your files are in different locations.

## 4. Run

```bash
cd video_pipeline
python main.py
```

The finished reel is written to `video_pipeline/output/noventa_reel.mp4`.

---

## What the script does (segment by segment)

| # | Face video | Background | Caption |
|---|-----------|------------|---------|
| 1 | 1.mp4 | Match card | 58% — إزاي طلعت؟ |
| 2 | 2.mp4 | CSV screenshot | الداتا — آخر ٥ ماتشات |
| 3 | 3.mp4 | Screen-rec (CSV view, 0–6 s) | الفورمة + المواجهات + الترتيب |
| 4 | 4.mp4 | Screen-rec (code weights, 6–11 s) | وزن لكل عامل ← رقم قوة |
| 5 | 5.mp4 | Screen-rec (logistic, 11–16 s) | رقم القوة ← نسبة الكسب |
| 6 | 6.mp4 | Screen-rec (terminal, 16–20 s) | نشغّل الكود… |
| 7 | 7.mp4 | Match card | 🇪🇬 58% ✖ 25% 🇳🇿 17% |
| 8 | 8.mp4 | Match card | إحنا في نوفينتا بنحلّل بالداتا |
| 9 | 9.mp4 | Match card | PERFORM · ANALYZE · DOMINATE |
| — | — | End-card (logo) | PERFORM · ANALYZE · DOMINATE |

---

## Adjusting timings

Each row in `TIMELINE` inside `main.py`:
```python
(video_num, bg_type, bg_key, duration_seconds, caption_text, is_arabic)
```

Change `duration_seconds` to make any segment longer or shorter.

For the screen-recording cuts, edit `SCREEN_CUTS`:
```python
SCREEN_CUTS = [
    (0.0,  6.0),   # what part of your screen-rec to use for segment 3
    (6.0, 11.0),   # segment 4
    ...
]
```

---

## Notes

- **Background removal is slow** — expect ~5–10 minutes per minute of face footage.
  The model (`u2net_human_seg`) is downloaded automatically on first run (~180 MB).
- **Arabic text** requires `arabic-reshaper` and `python-bidi` (already in `requirements.txt`).
- **Output spec**: 1080×1920, 30 fps, H.264, 8 Mbps — ready to upload directly to Instagram Reels or TikTok.
