"""Shubham's slides for the recorded presentation (simulation + vision-based tagging), with speaker notes.
Numbers are read from result files, never typed by hand.

  python report/slides/make_slides.py  -> report/slides/shubham_sim_perception.pptx
"""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
INK = RGBColor(0x1F, 0x29, 0x33)
MUTED = RGBColor(0x52, 0x60, 0x6D)
ACCENT = RGBColor(0x15, 0x65, 0xC0)


def j(p):
    p = REPO / p
    return json.loads(p.read_text()) if p.exists() else {}


per = j("results/perception/summary.json")
test = per.get("heridal_test", {})
simh = per.get("sim_heldout", {})
short = j("results/perception/shortcut_test.json")
simr = j("results/sim/summary.json")
thr = j("data/models/threshold.json")


def f(x, nd=2, unit=""):
    return "n/a" if x is None else f"{x:.{nd}f}{unit}"


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide(title, kicker, bullets, image=None, img_left=True, notes="", img_w=6.6, caption=None):
    s = prs.slides.add_slide(BLANK)
    tb = s.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12), Inches(0.5)).text_frame
    tb.text = kicker.upper()
    tb.paragraphs[0].runs[0].font.size = Pt(12)
    tb.paragraphs[0].runs[0].font.color.rgb = ACCENT
    tb.paragraphs[0].runs[0].font.bold = True
    tt = s.shapes.add_textbox(Inches(0.6), Inches(0.7), Inches(12), Inches(0.9)).text_frame
    tt.text = title
    tt.paragraphs[0].runs[0].font.size = Pt(30)
    tt.paragraphs[0].runs[0].font.bold = True
    tt.paragraphs[0].runs[0].font.color.rgb = INK
    x_img, x_txt = (0.6, 0.6 + img_w + 0.4) if img_left else (13.333 - 0.6 - img_w, 0.6)
    txt_w = 13.333 - 1.2 - img_w - 0.4 if image else 12
    pic = None
    if image and (REPO / image).exists():
        pic = s.shapes.add_picture(str(REPO / image), Inches(x_img), Inches(1.75), width=Inches(img_w))
        if pic.height > Inches(5.3):
            ratio = Inches(5.3) / pic.height
            pic.height = Inches(5.3)
            pic.width = Emu(int(pic.width * ratio))
            if img_left:   # narrow (portrait) image: pull the text in next to it
                x_txt = pic.width / 914400 + 0.6 + 0.5
                txt_w = 13.333 - 0.6 - x_txt
        if caption:
            c = s.shapes.add_textbox(Inches(x_img), Inches(1.75) + pic.height + Inches(0.05), Inches(img_w),
                                     Inches(0.4)).text_frame
            c.text = caption
            c.paragraphs[0].runs[0].font.size = Pt(10)
            c.paragraphs[0].runs[0].font.color.rgb = MUTED
    body = s.shapes.add_textbox(Inches(x_txt if image else 0.6), Inches(1.8), Inches(txt_w), Inches(5.2)).text_frame
    body.word_wrap = True
    for i, b in enumerate(bullets):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        sub = b.startswith("  ")
        p.text = ("– " if sub else "") + b.strip()
        p.level = 1 if sub else 0
        p.space_after = Pt(6 if sub else 10)
        for r in p.runs:
            r.font.size = Pt(14 if sub else 17)
            r.font.color.rgb = MUTED if sub else INK
    s.notes_slide.notes_text_frame.text = notes
    return s


# 1 -------------------------------------------------------------------------------------------
slide("A simulator built for hundreds of missions", "Simulation environment",
      ["Real disaster ground: LINZ aerial photos after Cyclone Gabrielle, 10 cm/px",
       "3 scouts at 40 m + coordinator at 60 m, kinematic flight with wind gusts",
       "Scenario generator: map size, NFZs, obstacles, victims, distractors, seed",
       f"Deterministic: same seed, byte-identical trace",
       f"  fast mode: {simr.get('fast_matrix_45_runs_s', 'n/a')} s for all 45 evaluation missions",
       f"  with rendered cameras + detector: {simr.get('frames_matrix_45_runs_min', 'n/a')} min for 45 missions (target < 180 min)",
       "Gazebo ≈ 1x real time, not repeatable → custom 2.5D Python sim"],
      image="results/sim/overview_medium.jpg", img_w=5.6,
      caption="Held-out medium map (480 x 720 m): scout lanes, NFZs (red), obstacles (grey), victims (x), distractors (+)",
      notes=(
          "I built the simulation environment. We need hundreds of missions, for the evaluation matrix and for "
          "falsification, so speed and repeatability mattered more than photorealistic physics. Gazebo with "
          "HD cameras ran at about real time and wasn't repeatable, so we wrote a 2.5D simulator in Python. "
          "The ground is real aerial photography of farmland flooded by Cyclone Gabrielle in New Zealand. The "
          "scenario generator takes a map size, no-fly zones, obstacles, victims, distractors and a seed, and "
          "the same seed always gives a byte-identical trace, which is what lets us replay counterexamples. "
          f"Without rendering, all 45 evaluation missions take {simr.get('fast_matrix_45_runs_s', 'n/a')} seconds, "
          "so falsification is cheap."))

# 2 -------------------------------------------------------------------------------------------
sc_b = short.get("B_distractors_only", {}).get("per_object_detection_rate")
sc_c = short.get("C_persons_only", {}).get("per_object_detection_rate")
slide("What a scout actually sees", "Camera + compositing",
      ["1280 x 960 nadir camera, 62° FOV, 3.8 cm/px at 40 m",
       "Exact homography render of the orthophoto from the true pose",
       "Real HERIDAL people pasted at known positions",
       "  crops from photos the detector never trained or tested on",
       "  colour match, sun shadow, blur match, sensor noise, JPEG",
       "Pasted rocks, shrubs, debris and fabric as distractors",
       f"Shortcut test: pasted non-people detected {f(sc_b, 2)} vs people {f(sc_c, 2)}",
       "  the detector is not just finding 'pasted things'"],
      image="results/sim/sample_frame_annotated.jpg", img_w=6.4,
      caption="Rendered frame (tuning seed): green = true person, blue = detection with score; the weak ones are false alarms on flood debris",
      notes=(
          "This is a real frame from a scout camera. We render the orthophoto through an exact pinhole "
          "homography from the drone's true pose, then paste real aerial photos of people from the HERIDAL "
          "search-and-rescue dataset, taken from photos the detector never saw. We match colour, add a sun "
          "shadow and blur and noise so pasted people aren't sharper than the ground. We also paste debris "
          "and clothing as distractors. That gives realistic false positives, and it lets us run a shortcut "
          "test: if the detector had learned 'pasted object' instead of 'person', distractors would be "
          f"detected as often as people. Measured on a tuning seed: distractors {f(sc_b)}, people {f(sc_c)}."))

# 3 -------------------------------------------------------------------------------------------
scout = per.get("scout_threshold", {}).get("conf")
sweep = {r["thr"]: r for r in per.get("threshold_sweep", {}).get("summary", [])}
reach = sweep.get(scout, {}).get("recall_ceiling")
med = simh.get("T_PER_3_tag_err_median")
slide("Vision-based person tagging", "Perception",
      ["YOLO11-s fine-tuned on HERIDAL (real SAR drone photos)",
       f"Official test split ({test.get('images', 'n/a')} photos, {test.get('gt_boxes', 'n/a')} people), evaluated once:",
       f"  AP50 {f(test.get('ap50_voc_allpoint'))} (target ≥ 0.50)",
       f"  precision {f(test.get('precision_at_thr'))}, recall {f(test.get('recall_at_thr'))} "
       f"at threshold {thr.get('conf', 'n/a')} chosen on validation",
       f"Simulated people are smaller and softer: scouts use threshold {scout} (tuning seeds)",
       f"  {f(reach)} of victims reach a true tag in one look",
       "Pixel → ground with the scout's noisy pose + covariance; one calibrated tag per look",
       f"Geotag error, held-out sim: median {f(med, 2, ' m')} (target ≤ 3 m)"],
      image="results/perception/heridal_test_example.jpg", img_w=6.2,
      caption=f"HERIDAL test photo: green = labelled person, red = detection >= {thr.get('conf', 'n/a')}",
      notes=(
          "For vision, we fine-tuned YOLO11 on HERIDAL, a real dataset of drone photos of people in "
          "wilderness search and rescue. We split it by photo, chose the model and threshold on validation, "
          f"and touched the official test set exactly once: AP50 {f(test.get('ap50_voc_allpoint'))}, "
          f"against a target of 0.5. "
          "In our simulated frames the same detector finds people less often, because at our camera's "
          "resolution people are smaller and the ground is softer than in its training photos. So, on tuning "
          f"seeds only, we lowered the scouts' per-frame threshold to {scout}, and let each scout fuse several "
          f"frames into one calibrated tag. Even so, {f(reach)} of victims get a true tag in one look, which "
          "is why re-looks by the coordinator matter. "
          "Each detection is projected to the ground using the scout's own noisy GPS and attitude, never the "
          f"true pose. On held-out seeds the median tag error is {f(med, 2, ' metres')}."))

# 4 -------------------------------------------------------------------------------------------
slide("Interfaces and what we can guarantee", "Architecture",
      ["Perception never sees ground truth: images + nav estimate only (unit-tested)",
       "Separation logged as closest approach per 0.1 s interval",
       "  logged value ≤ true continuous separation → ρ > 0 is sound for the sim trajectory",
       "NFZs rasterised with a 5 m margin; paths use reachable cells only",
       "Comms: per-link loss, delay, range, blackouts; tags stored and forwarded",
       "Same 10 Hz trace feeds RTAMT monitors, dashboard and scoring"],
      image="report/figures/architecture.png", img_left=False, img_w=7.0,
      notes=(
          "Finally, the interfaces. Perception and the coordinator only ever see images, each drone's noisy "
          "navigation estimate, and messages through a lossy radio model; ground truth goes only to the "
          "trace and the scorer, and a unit test enforces that. Two logging choices matter for the formal "
          "part: separation is logged as the exact closest approach within each tenth of a second, so it can "
          "never be overstated by sampling, and no-fly zones have a five-metre margin built into the map. "
          "That trace is what Hirak's STL monitors and falsification run on."))

prs.save(OUT / "shubham_sim_perception.pptx")
print(OUT / "shubham_sim_perception.pptx")
