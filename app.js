/* Wiring: the file, the controls, and the run.
 *
 * Everything expensive lives in detector.js, inpaint.js and render.js. This
 * file only decides what to hand them and what to say while they work.
 */

import { loadDetector, backendName, COCO_CLASSES } from "./detector.js";
import { loadInpainter, inpaintBackendName } from "./inpaint.js";
import { renderVideo } from "./render.js";

const $ = (id) => document.getElementById(id);
const source = $("source");

const state = {
  file: null,
  objectUrl: null,
  clip: null,
  running: false,
  cancelled: false,
};

/* Things this needs that an older browser may not have. Checked up front,
 * because finding out halfway through a render is worse than not starting. */
const UNSUPPORTED = [];
if (!("requestVideoFrameCallback" in HTMLVideoElement.prototype)) {
  UNSUPPORTED.push("requestVideoFrameCallback");
}
if (typeof MediaRecorder === "undefined") UNSUPPORTED.push("MediaRecorder");
if (!HTMLCanvasElement.prototype.captureStream) UNSUPPORTED.push("captureStream");

if (UNSUPPORTED.length) {
  setStatus(`This browser is missing ${UNSUPPORTED.join(", ")}. `
            + "Chrome or Edge will work.", true);
  $("drop").style.opacity = "0.5";
}

if (!navigator.gpu) {
  $("backend").textContent = "cpu";
  $("backendbadge").title =
    "No WebGPU here, so both models fall back to WASM — around four times "
    + "slower. Chrome on a recent machine has it.";
}

function setStatus(message, bad = false) {
  $("status").textContent = message;
  $("status").classList.toggle("bad", bad);
}

/* ------------------------------------------------------------------ clip */
/* No browser API reports a file's frame rate, so it is measured: play a
 * fraction of a second and count the frames that actually arrive. The render
 * keys off this, and guessing 30 for a 25 fps clip renders it at the wrong
 * speed. */
async function measureFps(video) {
  const times = [];
  try {
    video.muted = true;
    video.currentTime = 0;
    await video.play();
    await new Promise((resolve) => {
      const tick = (now, meta) => {
        times.push(meta.mediaTime);
        if (times.length >= 12) return resolve();
        video.requestVideoFrameCallback(tick);
      };
      video.requestVideoFrameCallback(tick);
      setTimeout(resolve, 2000);        // a clip too short to sample
    });
  } catch {
    return 30;
  } finally {
    video.pause();
    video.currentTime = 0;
  }
  const gaps = times.slice(1).map((t, i) => t - times[i]).filter((g) => g > 1e-4);
  if (!gaps.length) return 30;
  gaps.sort((a, b) => a - b);
  return Math.min(120, Math.max(1, 1 / gaps[Math.floor(gaps.length / 2)]));
}

function describeClip() {
  const { duration, width, height, fps } = state.clip;
  $("clipinfo").hidden = false;
  $("clipinfo").innerHTML =
    `<b>${state.file.name}</b> · ${width}×${height} · ${fps.toFixed(2)} fps · `
    + `${duration.toFixed(1)}s · ${(state.file.size / 1e6).toFixed(1)} MB`;
  $("dropmsg").textContent = "Drop another video, or click to choose";
  $("seconds").max = String(Math.max(1, Math.ceil(duration)));
  if (Number($("seconds").value) > duration) {
    $("seconds").value = String(Math.max(1, Math.floor(duration)));
  }
  paintOutputs();
}

async function loadFile(file) {
  if (!file) return;
  if (!file.type.startsWith("video/")) {
    return setStatus("that does not look like a video", true);
  }
  setStatus("reading the clip…");
  state.file = file;
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = URL.createObjectURL(file);
  source.src = state.objectUrl;

  try {
    await new Promise((resolve, reject) => {
      source.onloadedmetadata = resolve;
      source.onerror = () => reject(new Error("the browser could not decode it"));
    });
  } catch (err) {
    state.clip = null;
    refreshGo();
    return setStatus(err.message, true);
  }

  state.clip = {
    duration: source.duration,
    width: source.videoWidth,
    height: source.videoHeight,
    fps: await measureFps(source),
  };
  // The preview keeps the clip's shape so nothing is squashed.
  const preview = $("preview");
  preview.width = 640;
  preview.height = Math.round(640 * state.clip.height / state.clip.width);
  $("previewsection").hidden = false;

  describeClip();
  setStatus("");
  refreshGo();
}

$("file").addEventListener("change", (e) => loadFile(e.target.files[0]));

const drop = $("drop");
["dragenter", "dragover"].forEach((type) =>
  drop.addEventListener(type, (e) => {
    e.preventDefault();
    drop.classList.add("over");
  }));
["dragleave", "drop"].forEach((type) =>
  drop.addEventListener(type, (e) => {
    e.preventDefault();
    drop.classList.remove("over");
  }));
drop.addEventListener("drop", (e) => loadFile(e.dataTransfer.files[0]));

/* -------------------------------------------------------------- controls */
function paintOutputs() {
  $("conf_v").textContent = Number($("conf").value).toFixed(2);
  $("dilate_v").textContent = `${$("dilate").value} px`;
  $("seconds_v").textContent = `${$("seconds").value} s`;
}

for (const id of ["conf", "dilate", "seconds"]) {
  $(id).addEventListener("input", paintOutputs);
}
paintOutputs();

/* Names to class ids. An unknown name is worth saying out loud rather than
 * silently dropping — it is nearly always a typo, and the render would come
 * back having removed the wrong things or nothing at all. */
function classFilter() {
  const raw = $("classes").value.trim();
  if (!raw) return { set: null, unknown: [] };
  const set = new Set();
  const unknown = [];
  for (const name of raw.split(",").map((s) => s.trim().toLowerCase())) {
    if (!name) continue;
    const index = COCO_CLASSES.indexOf(name);
    if (index === -1) unknown.push(name);
    else set.add(index);
  }
  return { set: set.size ? set : null, unknown };
}

function refreshGo() {
  $("go").disabled = UNSUPPORTED.length > 0 || state.running || !state.clip;
}

/* ----------------------------------------------------------------- render */
const STAGE_LABELS = {
  analyse: "finding and filling",
  compose: "rebuilding the video",
};

function showStage(stage, done, total, note) {
  $("progresswrap").hidden = false;
  $("stage").textContent =
    `${STAGE_LABELS[stage] || stage} — ${done}/${total}${note ? ` · ${note}` : ""}`;
  $("fill").style.width = `${(done / Math.max(total, 1)) * 100}%`;
}

$("go").addEventListener("click", async () => {
  if (state.running) return;
  const { set: classSet, unknown } = classFilter();
  if (unknown.length) {
    return setStatus(
      `not a COCO class: ${unknown.join(", ")}. `
      + "Leave the field empty to remove everything.", true);
  }

  state.running = true;
  state.cancelled = false;
  refreshGo();
  $("cancel").hidden = false;
  $("resultsection").hidden = true;
  $("download").hidden = true;
  setStatus("");

  try {
    setStatus("loading the detector…");
    await loadDetector((note) => setStatus(`${note}…`));
    setStatus("loading the inpainting model…");
    await loadInpainter((note) => setStatus(`${note}…`));
    $("backend").textContent = backendName() === inpaintBackendName()
      ? backendName()
      : `${backendName()} + ${inpaintBackendName()}`;

    setStatus("rendering — this tab has to stay in front");
    const started = performance.now();
    const { blob, stats } = await renderVideo({
      video: source,
      fps: state.clip.fps,
      maxSeconds: Number($("seconds").value),
      workWidth: Number($("work").value),
      conf: Number($("conf").value),
      classFilter: classSet,
      dilate: Number($("dilate").value),
      drawBoxes: $("boxes").checked,
      keepAudio: $("audio").checked,
      preview: $("preview"),
      onStage: (...args) => {
        if (state.cancelled) throw new Error("cancelled");
        showStage(...args);
      },
    });
    const elapsed = (performance.now() - started) / 1000;

    // The extension has to follow what the recorder actually produced. A file
    // named .mp4 that is really WebM is worse than either.
    const extension = blob.type.includes("mp4") ? "mp4" : "webm";
    const url = URL.createObjectURL(blob);
    $("result").src = url;
    $("download").href = url;
    $("download").hidden = false;
    $("download").textContent = `Download ${extension}`;
    $("download").download =
      `${(state.file.name || "clip").replace(/\.[^.]+$/, "")}-removed.${extension}`;
    $("resultsection").hidden = false;
    $("resultstats").innerHTML =
      `<b>${stats.removed}</b> objects removed across <b>${stats.frames}</b> `
      + `frames · filled at ${stats.workSize} · ${elapsed.toFixed(1)}s `
      + `(${(elapsed / stats.frames).toFixed(2)}s per frame) · `
      + `${(blob.size / 1e6).toFixed(1)} MB ${extension}`
      + `${stats.hadAudio ? " with sound" : " (silent)"}`;
    setStatus("done");
  } catch (err) {
    setStatus(
      err.message === "cancelled" ? "cancelled" : `it stopped: ${err.message}`,
      err.message !== "cancelled");
  } finally {
    state.running = false;
    $("cancel").hidden = true;
    $("progresswrap").hidden = true;
    $("fill").style.width = "0";
    source.pause();
    source.playbackRate = 1;
    refreshGo();
  }
});

$("cancel").addEventListener("click", () => {
  state.cancelled = true;
  setStatus("stopping after this frame…");
});
