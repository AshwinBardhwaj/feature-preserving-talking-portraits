// Builds presentation/talking_portraits.pptx. Run from the project root, after presentation/make_assets.py:
//   NODE_PATH=<dir with pptxgenjs>/node_modules node presentation/build_deck.js <path to pptx skill>/scripts/apply_theme.js
//   python presentation/add_video_autoplay.py presentation/talking_portraits.pptx
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.argv[2]);

const ROOT = path.join(__dirname, "..");
const A = (name) => path.join(__dirname, "assets", name);
const b64 = (name) => "image/png;base64," + fs.readFileSync(A(name)).toString("base64");
const THEME = {
  name: "Vermeer", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "14181F", lt1: "FFFFFF", dk2: "0F4D92", lt2: "F1F4F8", accent1: "0F4D92", accent2: "D9A441",
            accent3: "B64342", accent4: "9A4D8E", accent5: "3775BA", accent6: "6B7280", hlink: "0F4D92", folHlink: "9A4D8E" },
};
const PINK = "E9A6A1";
const PAINTINGS = [["van_gogh", "Van Gogh"], ["rembrandt", "Rembrandt"], ["mona_lisa", "Mona Lisa"], ["young_woman", "Young Woman"]];
const round1 = (v) => Math.round(10 * v) / 10;
const percentChange = (value, baseline) => 100 * (value / baseline - 1);

// Phase-1 ablation: 95th-percentile stroke stretch, % change against uniform stiffness.
function ablationStretch() {
  const [header, ...rows] = fs.readFileSync(path.join(ROOT, "runs/brushstroke_review/phase1/summary.csv"), "utf8").trim().split(/\r?\n/).map((l) => l.split(","));
  const column = header.indexOf("tangential_stretch_p95");
  const value = (portrait, variant) => Number(rows.find((r) => r[0] === portrait && r[1] === variant)[column]);
  return (variant) => PAINTINGS.map(([key]) => round1(percentChange(value(key, variant), value(key, "uniform"))));
}

// Stroke-dab arm on Van Gogh (runs/stroke-dab-arm-001, tools/stroke_dab_experiment.py): % change against uniform stiffness.
const readJson = (...parts) => JSON.parse(fs.readFileSync(path.join(ROOT, ...parts), "utf8"));
const dabArm = readJson("runs/stroke-dab-arm-001/van_gogh/summary.json");
const dabChange = (measure) => Math.round(percentChange(dabArm.arms.stroke_dabs[measure], dabArm.arms.uniform[measure]));
const signed = (v) => (v > 0 ? "+" : "\u2212") + Math.abs(v) + "%";
// Stroke dabs across styles (runs/stroke-dabs-001, tools/stroke_dab_study.py) and the speech-coupled renders.
const dabStats = (key) => readJson("runs/stroke-dabs-001", key, "stats.json");
const STYLE_TILES = [["van_gogh_1887", "Van Gogh, 1887", "Divisionist dabs"], ["renoir_samary", "Renoir, 1877", "Loose impressionist"],
                     ["rembrandt", "Rembrandt, 1659", "Impasto and glazes"], ["modigliani_hebuterne", "Modigliani, 1919", "Flat, outlined colour"],
                     ["mona_lisa", "Leonardo, Mona Lisa", "Sfumato"], ["sharaku_oniji", "Sharaku, 1794", "Woodblock print"]];
const STYLE_CLIPS = [["van_gogh", "Van Gogh, 1889"], ["van_gogh_1887", "Van Gogh, 1887"], ["renoir_samary", "Renoir"], ["rembrandt", "Rembrandt"],
                     ["mona_lisa", "Mona Lisa"], ["young_woman", "Vermeer"]];
const clipRuns = STYLE_CLIPS.map(([key]) => readJson("runs/expressive-styles-001", key, "summary.json"));

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  pres.title = "Talking Portraits That Keep Their Brushwork";
  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "TITLE_DARK", background: { color: C.text1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.7, w: 6.6, h: 2.6, fontSize: 44, bold: true, color: C.background1, valign: "top", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 4.5, w: 6.2, h: 1.2, fontSize: 20, color: C.background2, valign: "top", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: C.background1 },
    slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.3, fontSize: 11, color: C.accent6, align: "right" },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.35, w: 12.33, h: 0.85, fontSize: 36, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
    ],
  });

  const text = (slide, value, x, y, w, h, opts = {}) =>
    slide.addText(value, Object.assign({ x, y, w, h, fontSize: 18, color: C.text1, margin: 0, valign: "top", isTextBox: true }, opts));
  const stat = (slide, x, y, w, big, label, color) => {
    text(slide, big, x, y, w, 0.7, { fontSize: 40, bold: true, color: color || C.accent1, fontFace: THEME.headFontFace });
    text(slide, label, x, y + 0.75, w, 0.65, { fontSize: 16 });
  };
  const barChart = (slide, series, colors, box) =>
    slide.addChart(pres.charts.BAR, series.map(([name, values]) => ({ name, labels: PAINTINGS.map((p) => p[1]), values })), Object.assign({
      barDir: "col", barGapWidthPct: 70, chartColors: colors,
      showLegend: true, legendPos: "b", legendFontSize: 14, legendFontFace: "+mn-lt", legendColor: THEME.colors.dk1,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.0;-0.0;0.0", dataLabelFontSize: 13, dataLabelFontFace: "+mn-lt", dataLabelColor: THEME.colors.dk1,
      catAxisLabelPos: "low", catAxisLabelFontSize: 14, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: THEME.colors.dk1, catGridLine: { style: "none" },
      valAxisLabelFormatCode: '0"%"', valAxisLabelFontSize: 12, valAxisLabelFontFace: "+mn-lt", valAxisLabelColor: THEME.colors.accent6, valGridLine: { color: "E5E7EB", size: 0.75 },
      showValAxisTitle: true, valAxisTitle: "Change vs. uniform stiffness", valAxisTitleFontSize: 13, valAxisTitleFontFace: "+mn-lt", valAxisTitleColor: THEME.colors.accent6,
    }, box));

  // 1. Title
  pres.addSection({ title: "Talk" });
  const add = () => pres.addSlide({ masterName: "CONTENT", sectionTitle: "Talk" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Talk" });
  s.addText("Talking Portraits That Keep Their Brushwork", { placeholder: "title" });
  s.addText("Speech-driven animation that bends a painting along its strokes", { placeholder: "body" });
  text(s, "CS180 Final Project", 0.7, 6.5, 5, 0.4, { fontSize: 14, color: C.accent2 });
  s.addMedia({ type: "video", path: A("short_head.mp4"), cover: b64("cover_short.png"), x: 7.95, y: 0.75, w: 5.085, h: 6.0, objectName: "Hero video" });
  s.addNotes("Play the clip first. This is Vermeer's Girl with a Pearl Earring speaking a line of audio. Nothing here is generated by a neural network: it is the original painting, warped by a triangle mesh. The lips follow the aligned sounds; the nods, brows, blinks and the glance are placed by rules from the same audio. Our question: can we animate a painting from speech without smearing the thing that makes it a painting, the brushwork?");

  // 2. Audio -> phonemes
  s = add();
  s.addText("First, find when each sound is spoken", { placeholder: "title" });
  s.addImage({ path: A("speech_alignment.png"), x: 0.5, y: 1.7, w: 12.33, h: 3.5, altText: "Audio waveform with the spoken words above it and a strip of timed phonemes below it" });
  text(s, [{ text: "A forced aligner ", options: { bold: true, color: C.accent1 } }, { text: "times every phoneme against the transcript." }], 0.5, 5.7, 12.33, 0.5, { fontSize: 22 });
  text(s, "Colour shows the mouth shape each sound needs.", 0.5, 6.25, 12.33, 0.4, { color: C.accent6 });
  s.addNotes("Step one is the audio. We give the Montreal Forced Aligner the recording and its transcript, and it returns the start and end time of every phoneme. That strip is the whole input to the animation: what sound, and when. The colours group phonemes by the mouth shape they need, which is the next slide.");

  // 3. Phonemes -> poses
  s = add();
  s.addText("Each sound maps to one of seven mouth poses", { placeholder: "title" });
  const poses = [["closed", "Closed", "B, M, P", "B64342"], ["open", "Open", "AA, AH, AY", "0F4D92"], ["wide", "Wide", "EH, EY, IY", "3775BA"],
                 ["rounded", "Rounded", "OW, UW, W", "42949E"], ["labiodental", "Lip–teeth", "F, V", "9A4D8E"]];
  const poseW = 2.25, poseH = poseW * 325 / 350, poseGap = (12.33 - 5 * poseW) / 4;
  poses.forEach(([file, label, phones, color], i) => {
    const x = 0.5 + i * (poseW + poseGap);
    s.addShape(pres.shapes.RECTANGLE, { x: x - 0.06, y: 1.74, w: poseW + 0.12, h: poseH + 0.12, fill: { color }, line: { type: "none" }, objectName: `${label} frame` });
    s.addImage({ path: A(`pose_${file}.png`), x, y: 1.8, w: poseW, h: poseH, altText: `Painting's mouth in the ${label.toLowerCase()} pose` });
    text(s, label, x, 4.1, poseW, 0.45, { fontSize: 22, bold: true, color });
    text(s, phones, x, 4.55, poseW, 0.4, { fontSize: 16, color: C.accent6 });
  });
  text(s, [{ text: "Every pose is the painting itself, ", options: { bold: true, color: C.accent1 } }, { text: "warped by the mesh. Plus rest and tongue consonants." }], 0.5, 5.75, 12.33, 0.5, { fontSize: 22 });
  s.addNotes("Each phoneme belongs to one of seven mouth-pose classes. Five are shown here; the other two are rest, for silence, and a neutral shape for tongue consonants like S, T and N. We authored each pose once by moving 32 control points on the lips, so every pose is the original paint, bent, never repainted.");

  // 4. Blending
  s = add();
  s.addText("Blending the poses removes the jitter", { placeholder: "title" });
  s.addImage({ path: A("lip_opening.png"), x: 0.5, y: 1.55, w: 8.4, h: 4.5, altText: "Lip opening over time: a stepped line for one pose per phoneme and a smooth line for the blended targets" });
  [["One pose per phoneme", PINK], ["Blended poses (ours)", THEME.colors.accent1]].forEach(([label, color], i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: 9.4, y: 1.78 + i * 0.5, w: 0.45, h: 0.09, fill: { color }, line: { type: "none" }, objectName: `Legend swatch ${i + 1}` });
    text(s, label, 10.0, 1.65 + i * 0.5, 2.83, 0.35, { fontSize: 16, valign: "middle" });
  });
  stat(s, 9.4, 3.05, 3.43, "−90%", "jerk in the lip motion");
  stat(s, 9.4, 4.75, 3.43, "5 of 5", "lip closures for B, M, P still land");
  s.addNotes("If we simply switch pose at every phoneme we get the pink line: the mouth snaps open and shut. Instead we blend neighbouring poses with a 45 millisecond Gaussian, and add an envelope around B, M and P so the lips still close fully. Jerk drops by 90 percent and all five closures in this clip are kept. The blue line is what the mesh is asked to follow: a target position for 32 lip control points in every frame.");

  // 5. Speech-coupled face motion
  s = add();
  s.addText("The rest of the face follows the voice", { placeholder: "title" });
  s.addImage({ path: A("motion_controls.png"), x: 0.5, y: 1.4, w: 7.6, h: 7.6 * 1680 / 2460, altText: "Six aligned time plots for the 6.5 second clip: voice loudness with pauses shaded, pitch, head roll nod and shift, brow raise, blink and glance, jaw and cheeks" });
  [["Nods and brows", "land on the stressed syllables and pitch peaks."], ["Blinks and glances", "fall in pauses, with seeded variation instead of a fixed period."],
   ["Jaw and cheeks", "follow the lip opening."], ["In silence", "the head eases back to rest."]].forEach(([head, body], i) =>
    text(s, [{ text: head + " ", options: { bold: true, color: C.accent1 } }, { text: body }], 8.5, 1.5 + i * 1.02, 4.33, 0.95, { fontSize: 18 }));
  text(s, "Authored rules, small amplitudes: about 1.5\u00B0 of roll, 1\u20132 px at the brows, under 1 px of gaze. Not measured from a speaker.", 8.5, 5.65, 4.33, 1.0, { fontSize: 14, color: C.accent6 });
  s.addNotes("Lips alone look like a mask, and a head that sways on a fixed sine looks like clockwork. So every other channel is now a function of the same recording. We take loudness and pitch from the audio, and pauses and stressed syllables from the alignment. The head nods on the prominent syllables and settles into a new slight pose each phrase; brows lift on pitch accents; blinks and a small glance are placed in the pauses, with seeded variation so they are not periodic; the jaw and cheeks follow the lip opening; in silence everything eases back to rest. These are authored rules with deliberately small amplitudes, not motion captured from a speaker, and the blink is a partial lid closure because a mesh warp cannot paint an eyelid over the eye. Every curve here is saved with the render and is reproducible from the seed.");

  // 6. Brush-aware mesh
  s = add();
  s.addText("The mesh bends where the paint allows", { placeholder: "title" });
  const cropW = 3.6 * 160 / 130, meshW = 3.6 * 433 / 512, panelGap = (12.33 - meshW - 2 * cropW) / 2;
  [["mesh_on_painting.png", meshW, "1  Mesh the painting", "Lip controls drive the mesh", "Triangle mesh over the painting with lip control points and the turban region outlined"],
   ["stroke_field.png", cropW, "2  Find the stroke direction", "Measured from the image, per pixel", "Short lines over the turban showing the local brushstroke direction"],
   ["stiffness.png", cropW, "3  Stiffen along the stroke", "Long axis is stiff; darker is stiffer", "One ellipse per mesh triangle, elongated along the brushstroke"]].reduce((x, [file, w, head, caption, alt]) => {
    s.addImage({ path: A(file), x, y: 1.5, w, h: 3.6, altText: alt });
    text(s, head, x, 5.3, w + panelGap - 0.1, 0.45, { fontSize: 20, bold: true, color: C.accent1 });
    text(s, caption, x, 5.78, w, 0.7, { fontSize: 16 });
    return x + w + panelGap;
  }, 0.5);
  s.addNotes("Step two is the painting. One: a triangle mesh covers it. The red points are the lip controls from the last slide and the border is pinned. Each frame we solve an as-rigid-as-possible deformation so the lips reach their targets. Two: inside the gold box, we estimate the brushstroke direction at every pixel from the image's structure tensor. Three, our contribution: each triangle gets a directional stiffness, stiff along the stroke and softer across it. So when the face moves, strokes keep their length and the give happens between them.");

  // 7. Ablation
  s = add();
  s.addText("Stroke direction protects stroke length", { placeholder: "title" });
  const stretch = ablationStretch();
  barChart(s, [["Confidence weighting only", stretch("auto")], ["Directional (ours)", stretch("anisotropic")]], [PINK, THEME.colors.accent1],
           { x: 0.5, y: 1.45, w: 8.4, h: 5.2, altText: "Stroke stretch, percent change versus uniform stiffness, on four paintings" });
  stat(s, 9.4, 1.75, 3.43, "4 of 4", "paintings with less stroke stretch");
  stat(s, 9.4, 3.45, 3.43, "3–7%", "less stretch than uniform stiffness");
  text(s, [{ text: "Trade-off: ", options: { bold: true, color: C.accent3 } }, { text: "slightly more shear than confidence weighting alone." }], 9.4, 5.2, 3.43, 1.0, { fontSize: 16 });
  s.addNotes("Does the direction term matter? Same mesh, same motion, same stiffness budget. The chart shows how much strokes stretch compared with plain uniform stiffness, so below zero is better. Blue is ours: lower on all four paintings, by three to seven percent. Pink weights stiffness by stroke confidence but ignores direction, and it is inconsistent: on Young Woman it is worse than uniform. The cost of stiffening one axis is a little more shear than the pink variant. Four paintings and margins of a few percent, so we treat this as a consistent direction, not a statistical claim.");

  // 8. Stroke units: dabs that match visible strokes
  s = add();
  s.addText("Stroke units that follow the visible dabs", { placeholder: "title" });
  const tileW = 3.95, tileH = tileW * 832 / 1120, tileGap = (12.33 - 3 * tileW) / 2;
  [["van_gogh_source.png", "Van Gogh, full-resolution scan", "Close-up of Van Gogh's beard: separate elongated strokes of orange, green and brown paint"],
   ["van_gogh_old_units.png", "Before: watershed blobs on the working canvas", "The same close-up at working resolution with large irregular outlined regions that each cover many strokes"],
   ["van_gogh_stroke_dabs.png", "Now: one unit per dab, on the scan", "The same close-up with thin yellow outlines around individual elongated strokes"]].forEach(([file, caption, alt], i) => {
    const x = 0.5 + i * (tileW + tileGap);
    s.addImage({ path: A(file), x, y: 1.4, w: tileW, h: tileH, altText: alt });
    text(s, caption, x, 1.4 + tileH + 0.08, tileW, 0.35, { fontSize: 15, bold: i === 2, color: i === 2 ? C.accent1 : C.accent6 });
  });
  const statY = 5.0, statW = 12.33 / 3;
  stat(s, 0.5, statY, statW - 0.3, Math.round(100 * dabArm.resolved_area_fraction) + "%", "of this Van Gogh is covered by resolved dabs");
  stat(s, 0.5 + statW, statY, statW - 0.3, signed(dabChange("interior_tangential_stretch_p95")), "stroke stretch inside dabs when they are stiffened");
  stat(s, 0.5 + 2 * statW, statY, statW - 0.3, signed(dabChange("seam_shear_deg_p95")), "shear at the seams between them", C.accent3);
  text(s, "Versus uniform stiffness, 95th percentile, this painting only. Strain moves to the seams; it does not vanish.", 0.5, 6.5, 11.6, 0.4, { fontSize: 14, color: C.accent6 });
  s.addNotes("We also tried treating each brushstroke as a unit. Our first segmentation, in the middle, was a watershed on the low-resolution working canvas: blobs that swallow several strokes and cut across others. On that canvas a Van Gogh stroke is two or three pixels wide, so no method could separate them. The new one works on the full-resolution scan: it smooths colour along the measured stroke direction, over-segments, then merges pieces while the result stays one stroke wide, and keeps only units that are elongated and stand out from their neighbours. On this painting those cover " + Math.round(100 * dabArm.resolved_area_fraction) + " percent of the surface. Stiffening the inside of each dab and leaving the seams soft cuts stretch inside dabs by about a third, but shear at the seams rises, and only about one mesh triangle in twelve fits wholly inside a dab, so over the whole moving region the change is small. It is a redistribution, not a free win, and we report it for this one painting because it is the only one of the four ablation portraits with enough resolved strokes for the number to mean anything.");

  // 9. Stroke dabs across styles
  s = add();
  s.addText("Not every painting has strokes to find", { placeholder: "title" });
  const colGap = 0.17, styleW = (12.33 - 5 * colGap) / 6, viewH = 2.25, viewW = viewH * 448 / 560;
  STYLE_TILES.forEach(([key, name, style], i) => {
    const x = 0.5 + i * (styleW + colGap), stats = dabStats(key), found = stats.outlines_drawn;
    const unitsH = styleW * 780 / 1050;
    s.addImage({ path: A(`style_${key}_view.png`), x: x + (styleW - viewW) / 2, y: 1.35, w: viewW, h: viewH, altText: `${stats.title}, with the close-up region boxed` });
    s.addImage({ path: A(`style_${key}_units.png`), x, y: 3.7, w: styleW, h: unitsH,
                 altText: found ? `Close-up of ${name} with outlines around the resolved dabs` : `Close-up of ${name}; no outlines are drawn because no individual strokes were resolved` });
    text(s, name, x, 5.25, styleW, 0.32, { fontSize: 15, bold: true });
    text(s, style, x, 5.57, styleW, 0.3, { fontSize: 13, color: C.accent6 });
    text(s, Math.round(100 * stats.resolved_area_fraction) + "%", x, 5.9, 0.75, 0.4, { fontSize: 22, bold: true, color: found ? C.accent1 : C.accent6, fontFace: THEME.headFontFace });
    text(s, found ? (stats.resolved_area_fraction >= 0.4 ? "resolved" : "some resolved") : "none to find", x + 0.78, 5.98, styleW - 0.78, 0.32, { fontSize: 13, color: found ? C.accent1 : C.accent6 });
  });
  text(s, "Share of each view covered by resolved dabs. Below 20% we draw no outlines: what passes there is craquelure and shading edges, not strokes.", 0.5, 6.5, 11.6, 0.4, { fontSize: 14, color: C.accent6 });
  s.addNotes("The same segmentation on six more kinds of paint handling; the Van Gogh from the last slide is thick impasto. Each column shows the portrait, a close-up of the boxed patch from the museum scan, and the share of the picture covered by units that pass as individual dabs. Van Gogh's 1887 divisionist self-portrait resolves well: separate commas of colour. Renoir is partial: distinct strokes in the hair and background, blended flesh. For Rembrandt, Modigliani, the Mona Lisa and the Sharaku woodblock print the answer is that there are no individual strokes to find, so we draw nothing rather than invent outlines. Two honest limits. The few units that do pass on the Mona Lisa follow cracks and shading edges. And Rembrandt's impasto is real but tone-on-tone: our test relies on a colour step between neighbouring strokes, so it misses relief that only raking light would show. For these paintings the method falls back to the per-pixel stroke direction, which needs no segmentation.");

  // 10. The same pipeline animating six paintings
  s = add();
  s.addText("One pipeline, six kinds of paint", { placeholder: "title" });
  const clipW = 12.33 / 6;
  s.addMedia({ type: "video", path: A("styles_montage.mp4"), cover: b64("cover_styles_montage.png"), x: 0.5, y: 1.85, w: 12.33, h: clipW * 560 / 448, objectName: "Six paintings speaking" });
  STYLE_CLIPS.forEach(([key, name], i) => text(s, name, 0.5 + i * clipW, 1.4, clipW, 0.4, { fontSize: 16, bold: true, valign: "middle" }));
  const folds = clipRuns.reduce((n, r) => n + r.foldovers, 0), minDet = Math.min(...clipRuns.map((r) => r.min_determinant));
  const strain = Math.max(...STYLE_CLIPS.map(([key]) => readJson("runs/expressive-styles-001", key, "geometry_recheck.json").max_head_fade_strain)), frames = clipRuns.reduce((n, r) => n + r.frames, 0);
  stat(s, 0.5, 4.75, 3.8, String(folds), `folded triangles in ${frames} frames`);
  stat(s, 4.6, 4.75, 3.8, minDet.toFixed(2), "smallest triangle area ratio (gate: above 0.05)");
  stat(s, 8.7, 4.75, 3.8, strain.toFixed(2), "largest strain where the head motion fades out (gate: below 0.4)");
  text(s, "Silent montage; each portrait is driven by its own recording. Modigliani and Sharaku: face landmarks could not be placed, so stroke analysis only.", 0.5, 6.5, 11.6, 0.4, { fontSize: 14, color: C.accent6 });
  s.addNotes("Play the video. The same code animates all six: landmarks from a face detector, the stroke-direction stiffness, lips from the aligned phonemes, and the speech-coupled head, brows, blinks and glances from each portrait's own recording. It is a silent montage because each has different audio; shorter clips hold their last frame. The geometry checks pass everywhere: no folded triangles, the smallest triangle keeps " + Math.round(100 * minDet) + " percent of its area, and strain where the head motion fades into the fixed border stays under the limit. These are geometric checks, not a judgement of how natural it looks; that still needs viewers. Two of the new works could not be animated. The detector found no face in the Sharaku print and misplaced the mouth on the Modigliani, and we did not hand-annotate them, so they appear only in the stroke analysis.");

  // 11. Renoir on its own, with sound
  const renoir = readJson("runs/expressive-styles-001/renoir_samary/summary.json");
  s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Talk" });
  s.addText("Renoir’s Jeanne Samary, speaking", { placeholder: "title" });
  s.addText("Loose impressionist paint, the same pipeline: lips from the aligned sounds; head, brows, blinks and glances from the voice.", { placeholder: "body" });
  text(s, "Portrait: Pierre-Auguste Renoir, 1877, Pushkin Museum. Audio: LibriSpeech excerpt, a modern reader.", 0.7, 6.5, 6.6, 0.4, { fontSize: 14, color: C.accent2 });
  s.addMedia({ type: "video", path: A("renoir_speaking.mp4"), cover: b64("cover_renoir.png"), x: 7.83, y: 0.75, w: 4.8, h: 6.0, objectName: "Renoir speaking video" });
  s.addNotes("Play the clip, with sound. This is the Renoir from the montage on its own: his 1877 portrait of the actress Jeanne Samary, painted in loose, feathered strokes. It speaks the same line of audio as the Vermeer on the title slide, a modern reader from LibriSpeech, so the voice is not the sitter's. Nothing is repainted: the lips follow the aligned phonemes, the jaw and cheeks follow the lips, and the nods, brow lifts, blinks and glances are placed by rules from the loudness, pitch and pauses of the recording. Geometry checks for this clip: " + renoir.foldovers + " folded triangles in " + renoir.frames + " frames, smallest triangle area ratio " + renoir.min_determinant.toFixed(2) + ". Limits: the open mouth is a dark recess with no teeth, the blink is a partial lid closure, and the lip timing is machine-aligned and not validated.");

  // 12. Comparison
  s = add();
  s.addText("Learned animators repaint; the mesh preserves", { placeholder: "title" });
  const colW = 12.33 / 4;
  s.addMedia({ type: "video", path: A("three_model_panels.mp4"), cover: b64("cover_three_model_panels.png"), x: 0.5, y: 1.95, w: 12.33, h: colW, objectName: "Three-model comparison video" });
  // Hallo2 as the diffusion baseline: runs/feature_preserving_review/triptych_hallo2 (third model is stored under the tool's key "echomimic").
  const cmp = readJson("runs/feature_preserving_review/triptych_hallo2/metrics.json").mean_over_frames;
  const stretchPct = (m) => (100 * cmp[m].turban_tangential_stretch_p95).toFixed(1) + "%";
  ["Source painting", "Ours: mesh", "SadTalker", "Hallo2 (diffusion)"].forEach((label, i) =>
    text(s, label, 0.5 + i * colW, 1.45, colW, 0.4, { fontSize: 18, bold: true, valign: "middle" }));
  text(s, "How far strokes stretch", 0.5, 5.4, colW - 0.3, 0.4, { fontSize: 18, bold: true });
  text(s, "Blue turban, 95th percentile, from optical flow. Lower is better. One seed, one painting.", 0.5, 5.85, colW - 0.4, 0.9, { fontSize: 14, color: C.accent6 });
  stat(s, 0.5 + colW, 5.3, colW - 0.2, stretchPct("mesh"), "paint warped, least distortion");
  stat(s, 0.5 + 2 * colW, 5.3, colW - 0.2, stretchPct("sadtalker"), "paint warped", C.text1);
  stat(s, 0.5 + 3 * colW, 5.3, colW - 0.2, stretchPct("echomimic"), "paint redrawn in every frame", C.accent3);
  s.addNotes("Play the video. Same painting and same audio through three systems: ours, SadTalker, and Hallo2, a diffusion model. The arrows are stroke directions from the source carried into each frame. Ours and SadTalker both warp the original pixels, with ours stretching the turban strokes less: " + stretchPct("mesh") + " against " + stretchPct("sadtalker") + ". Hallo2 keeps the face and the painting recognisable, but it re-synthesises every frame, so the turban is redrawn and its strokes move about three times as much as ours: " + stretchPct("echomimic") + ". Shear and stroke angle rank the three the same way. Watch the cheek in the Hallo2 panel: in two stretches it turns the painting's crack pattern into deep skin creases. Caveats: these numbers come from optical flow, which has a large noise floor, so trust the ranking more than the sizes. Hallo2 was given a sharper, wider crop of the scan and lets the head drift a few degrees, and both of those count against it here. One seed, one painting, one diffusion model; an earlier EchoMimic run failed outright on a tight crop and is not shown.");

  // 13. Woolf: a historical voice on a historical portrait
  s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Talk" });
  s.addText("A voice from 1937, a face from 1917", { placeholder: "title" });
  s.addText("No film of Virginia Woolf is known. A painted portrait and her one surviving recording are enough to let her speak.", { placeholder: "body" });
  text(s, "Portrait: Roger Fry, c. 1917, oil on board. Audio: BBC talk “Craftsmanship”, 1937, unprocessed apart from gain.", 0.7, 6.5, 6.6, 0.4, { fontSize: 14, color: C.accent2 });
  s.addMedia({ type: "video", path: A("woolf_speaking.mp4"), cover: b64("cover_woolf.png"), x: 7.83, y: 0.75, w: 4.8, h: 6.0, objectName: "Woolf speaking video" });
  s.addNotes("This is why it matters. Virginia Woolf died in 1941. One recording of her voice is known to survive, a BBC talk called Craftsmanship from April 1937, and we found no source describing any film of her. Roger Fry painted her in oil around 1917. We took forty seconds of the talk, transcribed it, checked the transcript against the published essay, aligned it, and drove the painting with it. The lips follow the aligned sounds and close on every B, P and M in the excerpt; the nods, brow lifts, blinks and glances are placed by the same rules as before, from the loudness, pitch and pauses of her voice. Only she moves: the figure is cut out along its silhouette and warped over the untouched background, so Fry's green ground stays exactly where he painted it. It is her real voice, with no voice cloning, and the face is Fry's paint, warped. Two things are ours. The inside of the mouth: Fry painted a closed mouth, so the teeth and the dark cavity are painted in procedurally, a few ivory dabs in colours sampled from the portrait itself. And a thin sliver of background that the head uncovers as it moves, under one percent of the picture, which is filled in from the surrounding paint. Caveats: the only free copy of the painting is 465 by 600 pixels, so it is soft; the blink is a partial lid closure; the timing is our alignment, not verified lip-sync; 'no film' means none known, not proven; and the head movement is ours, not a record of how she moved. The same pipeline can give motion to anyone we have a portrait and a recording of, but never a video. We first tried Robert Browning's 1889 wax cylinder, but the recording is too noisy to follow.");

  // 14. Long clip + close
  s = add();
  s.addText("One minute of speech: no folds, no drift", { placeholder: "title" });
  s.addMedia({ type: "video", path: A("long_head.mp4"), cover: b64("cover_long.png"), x: 0.7, y: 1.45, w: 4.07, h: 4.8, objectName: "63-second render" });
  s.addImage({ path: A("drift_over_time.png"), x: 5.4, y: 1.35, w: 7.0, h: 7.0 * 3400 / 4800, altText: "Head roll, stroke stretch, shear, angle change and smallest triangle area over 63 seconds" });
  text(s, [{ text: "Next: ", options: { bold: true, color: C.accent1 } }, { text: "random-direction control, a perceptual study, diffusion for lighting on top of the mesh." }], 0.5, 6.45, 11.6, 0.5);
  s.addNotes("Finally, stability. Every frame is solved from the untouched painting, so errors cannot accumulate. Over 63 seconds and 1,900 frames with the speech-coupled head, brow, blink and glance motion there are no foldovers and stroke distortion stays flat. One caveat: in 4 frames the strain where the head motion fades into the fixed border is 0.42, just over our 0.4 limit; the earlier fixed-rhythm render peaked at 0.44. Next steps: a random-direction control to confirm the direction term is the cause, a perceptual study, and using diffusion only for lighting while the mesh keeps control of geometry.");

  const out = path.join(__dirname, "talking_portraits.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
