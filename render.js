/* The render: video in, video out, with everything the detector found taken
 * out of it and the background closed over the gap.
 *
 * Two passes over the clip, and both PLAY it rather than seeking through it.
 * Stepping frame by frame with currentTime is the obvious way to read a video
 * and it is a trap -- it asks the decoder to jump to an arbitrary frame
 * hundreds of times a second, which is the thing it is worst at, and on a
 * large h264 it breaks Chromium's decoder outright. Playing is what a decoder
 * is built for. requestVideoFrameCallback then hands over every frame that is
 * actually presented, with its real timestamp.
 *
 *   1. analyse   play the clip. For each frame: find the objects, build one
 *                mask covering all of them, fill the whole frame once, and
 *                keep only the pieces that changed.
 *   2. compose   play the clip again and paste those pieces back in real
 *                time, recording picture and sound together.
 *
 * Why keep pieces rather than filled frames: a 1280x720 canvas is 3.7 MB, so
 * a ten second clip held as filled frames is most of a gigabyte. Outside the
 * mask the fill is identical to the video underneath it -- measured at 0.06
 * of 255 -- so everything but the patches is a copy of something already on
 * screen.
 *
 * Pass 2 plays rather than drawing from an array because a canvas has no
 * soundtrack. The video element's audio is routed into the recorder alongside
 * the canvas, which means the clip has to actually run.
 *
 * A known limit, worth understanding before judging the output: each frame is
 * filled independently, with no knowledge of the frames either side. Where
 * the fill has to invent a lot -- a big object against a busy background --
 * what it invents differs slightly frame to frame and the result shimmers.
 * Fixing that properly means a model that sees several frames at once
 * (ProPainter and its relatives), which is a server-sized job, not a browser
 * one. Small objects against plain backgrounds do not show it.
 */

import { detectWithMask } from "./detector.js";
import { inpaintFrame } from "./inpaint.js";

const BOX_COLOR = "#00e5a0";
const BOX_WIDTH = 2;
const LABEL_FONT = "12px ui-monospace, SFMono-Regular, Menlo, monospace";

/* How far a patch reaches past the box it was cut from.
 *
 * The mask is deliberately grown past the outline, so the pixels the fill
 * changed reach past the box too. Cutting a patch at the box exactly leaves
 * that grown rim behind — a faint outline of the thing that was removed,
 * which is the one result this app must not produce. */
const PATCH_PAD = 16;

const MEDIA_ERRORS = {
  1: "the decode was aborted",
  2: "the network dropped mid-decode",
  3: "the browser could not decode this file",
  4: "this format is not supported",
};

/* Seek to a timestamp and wait for the frame to really be there.
 *
 * The 'seeked' event is the only honest signal: reading currentTime back
 * tells you what was asked for, not what was decoded, and drawing before then
 * silently paints the previous frame. A seek can also never answer at all --
 * a long clip is not fully buffered when its metadata arrives -- so this
 * times out by RESOLVING rather than rejecting. The previous frame is a far
 * better outcome than a dead render. */
function seekTo(video, time, timeoutMs = 10000) {
  return new Promise((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      video.removeEventListener("seeked", finish);
      resolve();
    };
    video.addEventListener("seeked", finish, { once: true });
    setTimeout(finish, timeoutMs);
    video.currentTime = time;
  });
}

function drawLabel(ctx, x, y, text) {
  ctx.font = LABEL_FONT;
  const w = ctx.measureText(text).width + 8;
  const top = Math.max(0, y - 16);
  ctx.fillStyle = "rgba(0,0,0,0.72)";
  ctx.fillRect(x, top, w, 16);
  ctx.fillStyle = BOX_COLOR;
  ctx.fillText(text, x + 4, top + 12);
}

function pickMimeType() {
  const wanted = [
    "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
    "video/mp4",
    "video/webm;codecs=vp9,opus",
    "video/webm",
  ];
  return wanted.find((t) => MediaRecorder.isTypeSupported(t)) || "";
}

/**
 * @param options {
 *   video       a <video> already holding the clip
 *   fps         the clip's measured frame rate
 *   maxSeconds  how much of the clip to render
 *   workWidth   the width detection and filling run at. The fill is by far
 *               the slowest step and its cost is per pixel, so this is the
 *               main speed/quality dial.
 *   conf, classFilter, dilate    passed through to the detector
 *   drawBoxes   draw the outline and label over the result
 *   keepAudio   route the clip's sound into the recording
 *   preview     a canvas to paint progress into
 *   onStage     (stage, done, total, note) => void
 * }
 */
export async function renderVideo(options) {
  const {
    video, fps, maxSeconds, workWidth, conf, classFilter, dilate,
    drawBoxes, keepAudio, preview, onStage,
  } = options;

  const width = video.videoWidth;
  const height = video.videoHeight;
  const duration = Math.min(video.duration, maxSeconds);
  const frameCount = Math.max(1, Math.round(duration * fps));

  const workW = Math.min(workWidth, width);
  const workH = Math.max(8, Math.round(height * workW / width));

  // null means "not looked at yet", [] means "looked at, nothing there" --
  // the difference is what tells the backfill below which frames were missed.
  const perFrame = new Array(frameCount).fill(null);
  const patches = new Array(frameCount).fill(null);

  const work = document.createElement("canvas");
  work.width = workW;
  work.height = workH;
  const workCtx = work.getContext("2d", { willReadFrequently: true });

  const capture = () => {
    const frame = document.createElement("canvas");
    frame.width = workW;
    frame.height = workH;
    frame.getContext("2d").drawImage(video, 0, 0, workW, workH);
    return frame;
  };

  /* Fill one frame, then cut out only the parts that changed. */
  const analyse = async (frame) => {
    const { detections, mask } = await detectWithMask(
      frame, workW, workH, { conf, classFilter, dilate });
    if (!detections.length) return { detections, patches: [] };

    const filled = await inpaintFrame(frame, mask, workW, workH);
    const cut = [];
    for (const det of detections) {
      const x0 = Math.max(0, det.x - PATCH_PAD);
      const y0 = Math.max(0, det.y - PATCH_PAD);
      const x1 = Math.min(workW, det.x + det.w + PATCH_PAD);
      const y1 = Math.min(workH, det.y + det.h + PATCH_PAD);
      if (x1 - x0 < 2 || y1 - y0 < 2) continue;
      const patch = document.createElement("canvas");
      patch.width = x1 - x0;
      patch.height = y1 - y0;
      patch.getContext("2d").drawImage(
        filled, x0, y0, x1 - x0, y1 - y0, 0, 0, x1 - x0, y1 - y0);
      cut.push({
        canvas: patch,
        x: Math.round(x0 * width / workW),
        y: Math.round(y0 * height / workH),
        w: Math.round((x1 - x0) * width / workW),
        h: Math.round((y1 - y0) * height / workH),
      });
    }
    return { detections, patches: cut };
  };

  const record = (index, result) => {
    // Boxes are scaled to the source here so pass 2 can draw them directly.
    perFrame[index] = result.detections.map((d) => ({
      className: d.className,
      conf: d.conf,
      x: Math.round(d.x * width / workW),
      y: Math.round(d.y * height / workH),
      w: Math.round(d.w * width / workW),
      h: Math.round(d.h * height / workH),
    }));
    patches[index] = result.patches;
  };

  // ------------------------------------------------- pass 1: analyse + fill
  //
  // Frames are copied off the video the instant they are presented -- cheap
  // -- and the slow work runs behind that on a queue. If the queue gets
  // ahead, playback is paused until it drains, so the decoder is never racing
  // the models.
  const BUFFER_HIGH = 4;
  const BUFFER_LOW = 1;
  const pending = [];
  let capturing = true;
  let paused = false;
  let captureError = null;

  video.muted = true;                 // pass 1 is silent; pass 2 is not
  await seekTo(video, 0);

  // Play SLOWER than real time, because the models are the slow half. At 1x a
  // 25 fps clip presents a frame every 40 ms and one frame of this work needs
  // rather longer, so frames go past unseen -- requestVideoFrameCallback only
  // reports what was actually presented, and a missed frame is simply gone.
  // The rate comes from a real measurement rather than a guess.
  workCtx.drawImage(video, 0, 0, workW, workH);
  const probeStart = performance.now();
  await analyse(work);
  const frameSeconds = Math.max(0.02, (performance.now() - probeStart) / 1000);
  video.playbackRate = Math.min(1, Math.max(0.0625, 0.7 / (fps * frameSeconds)));

  await video.play();

  const capturingDone = new Promise((resolve) => {
    const onFrame = (now, meta) => {
      const time = meta?.mediaTime ?? video.currentTime;
      if (!capturing || time >= duration) {
        capturing = false;
        return resolve();
      }
      const index = Math.round(time * fps);
      if (index < frameCount && perFrame[index] === null
          && !pending.some((q) => q.index === index)) {
        pending.push({ index, canvas: capture() });
      }
      if (pending.length >= BUFFER_HIGH && !paused) {
        paused = true;
        video.pause();
      }
      video.requestVideoFrameCallback(onFrame);
    };
    video.requestVideoFrameCallback(onFrame);
    video.addEventListener("ended", () => { capturing = false; resolve(); },
                           { once: true });
    video.addEventListener("error", () => {
      captureError = new Error(
        "the video errored while playing"
        + (video.error ? ` — ${MEDIA_ERRORS[video.error.code] || ""}` : ""));
      capturing = false;
      resolve();
    }, { once: true });
  });

  let seen = 0;
  const drain = async () => {
    while (capturing || pending.length) {
      const item = pending.shift();
      if (!item) {
        await new Promise((r) => setTimeout(r, 8));
        continue;
      }
      record(item.index, await analyse(item.canvas));
      if (preview) {
        const ctx = preview.getContext("2d");
        ctx.drawImage(item.canvas, 0, 0, preview.width, preview.height);
        for (const p of patches[item.index] || []) {
          ctx.drawImage(p.canvas,
            p.x * preview.width / width, p.y * preview.height / height,
            p.w * preview.width / width, p.h * preview.height / height);
        }
      }
      onStage?.("analyse", Math.min(++seen, frameCount), frameCount);

      if (paused && pending.length <= BUFFER_LOW && capturing) {
        paused = false;
        video.play().catch(() => { /* ended underneath us */ });
      }
    }
  };

  await Promise.all([capturingDone, drain()]);
  video.pause();
  video.playbackRate = 1;
  if (captureError) throw captureError;

  // Whatever playback missed, fetch by seeking. Slowing the video makes this
  // rare rather than impossible -- a stall, a dropped frame, a rate still
  // slightly too fast -- and a handful of seeks is perfectly safe. It was
  // doing this hundreds of times a second that broke the decoder.
  const missing = [];
  for (let i = 0; i < frameCount; i++) {
    if (perFrame[i] === null) missing.push(i);
  }
  if (missing.length) {
    onStage?.("analyse", frameCount - missing.length, frameCount,
              `filling ${missing.length} missed frames`);
    for (const index of missing) {
      await seekTo(video, index / fps);
      record(index, await analyse(capture()));
    }
  }
  for (let i = 0; i < frameCount; i++) {
    if (perFrame[i] === null) perFrame[i] = [];
  }

  const detections = perFrame.reduce((n, f) => n + f.length, 0);
  if (!detections) {
    throw new Error(
      "nothing was detected — try a lower confidence, or check the class filter");
  }

  // ----------------------------------------------------- pass 2: compose
  const out = document.createElement("canvas");
  out.width = width;
  out.height = height;
  const outCtx = out.getContext("2d");

  const stream = out.captureStream(0);
  const frameTrack = stream.getVideoTracks()[0];

  // A canvas has no soundtrack, so the clip's own audio is routed into the
  // recorder's stream. Nothing is connected to the speakers: the graph ends
  // at the recorder, so a render is silent to sit through but not silent in
  // the file.
  //
  // The resume() is load-bearing and its absence is vicious. An AudioContext
  // created without a recent user gesture starts SUSPENDED, and a suspended
  // context's MediaStreamDestination produces no samples at all -- at which
  // point MediaRecorder waits for audio that never arrives and writes a file
  // of almost nothing. The render looks like it worked and the download is a
  // few kilobytes. By pass 2 the click that started it is minutes old, which
  // is exactly when a context is most likely to be suspended.
  let audioContext = null;
  let hadAudio = false;
  if (keepAudio) {
    try {
      audioContext = new AudioContext();
      if (audioContext.state === "suspended") await audioContext.resume();
      if (audioContext.state === "running") {
        // Only ever once per element: a second call throws for the lifetime
        // of the page, so it is cached on the element itself.
        if (!video.__sourceNode) {
          video.__sourceNode = audioContext.createMediaElementSource(video);
        }
        const destination = audioContext.createMediaStreamDestination();
        video.__sourceNode.connect(destination);
        const track = destination.stream.getAudioTracks()[0];
        if (track) {
          stream.addTrack(track);
          hadAudio = true;
        }
      }
    } catch {
      // A clip with no audio track, or a context that will not start. Better
      // a silent render than no render.
      hadAudio = false;
    }
  }

  const mimeType = pickMimeType();
  const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
  const chunks = [];
  recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  const finished = new Promise((resolve) => { recorder.onstop = resolve; });
  recorder.start();

  video.muted = !hadAudio;
  await seekTo(video, 0);
  let painted = 0;
  await video.play();

  await new Promise((resolve) => {
    const onFrame = (now, meta) => {
      const time = meta?.mediaTime ?? video.currentTime;
      if (time >= duration) return resolve();

      const index = Math.min(frameCount - 1, Math.round(time * fps));
      outCtx.drawImage(video, 0, 0, width, height);

      // Each patch carries its own rectangle rather than borrowing its box's:
      // it reaches past the box by PATCH_PAD so the grown edge of the mask
      // goes back too, and pasting it into the box would squeeze that rim
      // into the frame instead of over it.
      for (const patch of patches[index] || []) {
        outCtx.drawImage(patch.canvas, patch.x, patch.y, patch.w, patch.h);
      }
      if (drawBoxes) {
        for (const det of perFrame[index]) {
          outCtx.strokeStyle = BOX_COLOR;
          outCtx.lineWidth = BOX_WIDTH;
          outCtx.strokeRect(det.x, det.y, det.w, det.h);
          drawLabel(outCtx, det.x, det.y,
                    `${det.className} ${det.conf.toFixed(2)}`);
        }
      }
      if (preview) {
        preview.getContext("2d")
          .drawImage(out, 0, 0, preview.width, preview.height);
      }
      frameTrack.requestFrame();
      painted++;
      onStage?.("compose", Math.min(painted, frameCount), frameCount);
      video.requestVideoFrameCallback(onFrame);
    };
    video.requestVideoFrameCallback(onFrame);
    video.addEventListener("ended", resolve, { once: true });
  });

  video.pause();
  recorder.stop();
  await finished;
  audioContext?.close();

  const blob = new Blob(chunks, { type: (mimeType || "video/webm").split(";")[0] });

  // A recording that produced almost nothing is a failure, not a result.
  // Handing over a two-kilobyte file no player will open is worse than saying
  // so, because it looks like the render worked.
  const minimumBytes = 8000 + painted * 200;
  if (blob.size < minimumBytes) {
    throw new Error(
      `the recorder produced only ${(blob.size / 1024).toFixed(0)} KB for `
      + `${painted} frames, which cannot be a real video. The removal itself `
      + `worked — this is the recording step.`);
  }

  return {
    blob,
    stats: {
      frames: frameCount,
      painted,
      detections,
      removed: patches.reduce((n, p) => n + (p ? p.length : 0), 0),
      width, height, duration, fps,
      workSize: `${workW}x${workH}`,
      mimeType: blob.type,
      hadAudio,
    },
  };
}
