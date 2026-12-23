"""Build the <3-minute demo video and the cover image, fully offline.

Needs: the site served at BASE_URL (python -m http.server 8765 --directory web),
Microsoft Edge (headless screenshots), Windows SAPI voices (narration), imageio-ffmpeg.

usage: python tools/make_video.py web/data/model.json OUT_DIR [BASE_URL]
writes OUT_DIR/cover.png, OUT_DIR/waitlist_fund_demo.mp4
"""
import os, sys, json, subprocess, wave, shutil
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

mj = json.load(open(sys.argv[1]))
out = os.path.abspath(sys.argv[2])
base = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8765/"
os.makedirs(out, exist_ok=True)
work = os.path.join(out, "_frames")
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
EDGE = next(p for p in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"] if os.path.exists(p))
W, H = 1280, 720

rows = mj["trained_on_rows"]
sp = mj["spotlight"]
best = next(r for r in mj["cv_metrics"] if r["model"] == "gradient boosting (tabular + text)")
pc = lambda v: f"{round(v * 100)} percent"

def font(size, bold=False):
    for name in (["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()

def cover(path):
    im = Image.new("RGB", (W, H), "#fff8ef")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 14], fill="#d9692b")
    # hourglass drawn as shapes (Windows fonts have no glyph for the emoji)
    x0, y0 = 80, 182
    d.rectangle([x0, y0, x0 + 56, y0 + 8], fill="#3b2414")
    d.rectangle([x0, y0 + 92, x0 + 56, y0 + 100], fill="#3b2414")
    d.polygon([(x0 + 6, y0 + 8), (x0 + 50, y0 + 8), (x0 + 28, y0 + 50)], fill="#d9692b")
    d.polygon([(x0 + 28, y0 + 50), (x0 + 6, y0 + 92), (x0 + 50, y0 + 92)], outline="#d9692b", width=4)
    d.polygon([(x0 + 16, y0 + 92), (x0 + 40, y0 + 92), (x0 + 28, y0 + 74)], fill="#d9692b")
    d.text((165, 170), "WaitList Fund", font=font(84, True), fill="#3b2414")
    d.text((80, 300), "Sponsor the wait of the rescue animals", font=font(46), fill="#3b2414")
    d.text((80, 360), "who will wait the longest.", font=font(46), fill="#3b2414")
    d.text((80, 480), f"Model trained on {rows:,} PetFinder.my listings · runs in the browser · $0 to host",
           font=font(28), fill="#7a6656")
    d.text((80, 600), "PetFinder.my AI Fur Good hackathon", font=font(26, True), fill="#d9692b")
    im.save(path)

# (name, url hash or None for cover, crop top y in a tall screenshot, narration)
SCENES = [
    ("cover", None, 0,
     "This is WaitList Fund, a fundraising system for PetFinder dot my. It sends donations to the rescue "
     "animals who will wait longest for a home, and it costs nothing to run."),
    ("donate", "#donate", 0,
     f"Every animal gets a transparent fundraising goal: the expected number of days in care, times the "
     f"daily cost of care, plus any vet bills still needed. The expected stay comes from a model trained on "
     f"{rows:,} historical PetFinder listings. Animals likely to wait more than a month are shown first."),
    ("donate-open", "#donate-open", 0,
     "A donor chooses how many days of care to sponsor. Gifts to long-wait animals are matched one to one "
     "by a sponsor pool. In production this opens the shelter's own hosted checkout, so the money goes "
     "straight to the shelter. In this demo, payments are simulated."),
    ("doctor", "#doctor-demo", 0,
     "Rescuers get a free Listing Doctor. Bobo's listing has one photo, an adoption fee and a short "
     "description. The model estimates his chance of adoption within thirty days, and lists the changes "
     "that went with faster adoption in past listings, such as more photos or no fee. The app is clear "
     "that these are associations, not guarantees."),
    ("how", "#how", 0,
     "The how it works page explains where the money comes from: donors, corporate sponsors, and "
     "optional boost packs for rescuers."),
    ("metrics", "#how", 590,
     f"Validation is grouped by rescuer, so no rescuer is in both training and testing. The model reaches "
     f"an area under the curve of {best['auc_long_stay(>=31d)']:.2f} for spotting long waits. Of the ten "
     f"percent of animals it ranks as highest risk, {pc(sp['top10pct_long_stay_rate'])} really did wait "
     f"more than a month, against {pc(sp['base_rate_long_stay'])} overall."),
    ("cost", "#how", 930,
     "The whole system is a static website, and the model runs in the visitor's browser. Hosting and "
     "inference cost zero dollars per thousand users, so every ringgit raised reaches the animals. "
     "Thank you."),
]

def shot(hash_, crop_y, path):
    tall = path + ".tall.png"
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    f"--window-size={W},{crop_y + H + 40}", "--virtual-time-budget=6000",
                    f"--screenshot={tall}", base + "?video=1" + hash_], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    im = Image.open(tall).convert("RGB")
    im.crop((0, crop_y, W, crop_y + H)).save(path)
    os.remove(tall)

def tts(text, path):
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "try { $s.SelectVoice('Microsoft Zira Desktop') } catch {}; $s.Rate = 0; "
          f"$s.SetOutputToWaveFile('{path}'); $s.Speak([Console]::In.ReadToEnd()); $s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], input=text, text=True, check=True, timeout=180)
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()

segs, total = [], 0.0
for i, (name, hash_, crop_y, text) in enumerate(SCENES):
    img = os.path.join(work, f"{i:02d}_{name}.png")
    if hash_ is None:
        cover(img)
        shutil.copy(img, os.path.join(out, "cover.png"))
    else:
        shot(hash_, crop_y, img)
    wav = os.path.join(work, f"{i:02d}.wav")
    dur = tts(text, wav) + 0.7
    total += dur
    seg = os.path.join(work, f"{i:02d}.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-loop", "1", "-i", img, "-i", wav,
                    "-af", "apad", "-t", f"{dur:.2f}", "-r", "30", "-c:v", "libx264", "-tune", "stillimage",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-ar", "44100", seg], check=True)
    segs.append(seg)
    print(f"scene {name}: {dur:.1f}s")

lst = os.path.join(work, "list.txt")
open(lst, "w").write("".join(f"file '{s}'\n" for s in segs))
final = os.path.join(out, "waitlist_fund_demo.mp4")
subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", final], check=True)
print(f"wrote {final}: {total:.0f}s ({'OK' if total < 180 else 'TOO LONG'} for the 3-minute limit)")
