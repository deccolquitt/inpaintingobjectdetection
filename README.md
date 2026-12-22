# Object Removal

Drop in a video, get it back with things taken out of it. YOLOv8n-seg finds
every object frame by frame, the outlines become one mask per frame, and
MI-GAN fills the hole from the surrounding picture.

Both models run **in the browser**. Nothing is uploaded, there is no API key
and no account, and the only server involved is the one serving the static
files. The cost is a 40 MB download on first use, cached afterwards.

## Running it

Any static server works — there is no build step.

    python3 -m http.server 3200      # then open http://localhost:3200

Pushing to `main` publishes it to GitHub Pages
(`.github/workflows/pages.yml`).

Chrome or Edge. WebGPU is what makes this usable — without it both models
fall back to WASM and run about four times slower.

## How it fits together

    index.html / style.css / app.js   the page and its controls
    detector.js                       YOLOv8n-seg -> detections + one mask
    inpaint.js                        MI-GAN -> frame with the mask filled
    render.js                         the two passes over the video
    models/                           yolov8n-seg.onnx, migan_pipeline.onnx
    vendor/ort/                       ONNX Runtime Web, vendored

`render.js` plays the clip twice. The first pass finds and fills every frame,
keeping only the pieces of picture that changed. The second pass plays it
again and pastes those pieces back while recording, which is how the sound
survives — a canvas has no soundtrack, so the audio has to be routed live
from the video element into the recorder.

## Things that were not obvious

**MI-GAN's mask polarity is inverted.** Black means remove, white means keep —
the opposite of every other mask here. Feeding it the wrong way round does not
error: it repaints the whole background and leaves the object alone.

**Segmentation, not boxes.** The mask *is* the hole, so a bounding box means
deleting background the object was never in front of and asking the model to
invent detail that was in the source. The mask decode was checked against
ultralytics at 0.91 IoU.

**The mask has to be grown a few pixels.** An outline lands just inside the
true edge and ignores motion blur, colour fringing and contact shadows. Leave
them and a faint ghost of the object stays behind.

**WebGPU is 4x faster than WASM** for MI-GAN — 289 ms against 1163 ms for one
640x360 fill on an M1 Pro. About another 300 ms per frame goes on plain
JavaScript packing pixels in and out of canvases.

## Outlines

The green box and label are drawn **on by default**, over the result rather
than under it, so they mark where something was removed. Seeing what the
detector actually caught is the fastest way to understand an output you did
not expect — a stray `tennis racket` on six frames explains itself instantly
and is invisible otherwise. Uncheck *Draw outlines* for a clean export.

## What it is bad at

Filling needs real background to copy from. Something small crossing a plain
wall vanishes cleanly. A crowd filling most of the frame does not — at 71%
of a frame masked the fill visibly invents.

Each frame is filled independently, so where the fill has to invent a lot it
invents differently each frame and the result shimmers. Fixing that means a
model that sees several frames at once, which is server-sized work.

## Measured

On an M1 Pro, 640x360, four people in shot, both models on WebGPU:

| | |
|---|---|
| detect + mask | ~285 ms |
| fill | ~840 ms |
| change inside the mask | 50.6 of 255 |
| change outside the mask | 0.009 of 255 |

That last row is the one that matters: the fill only touches what the mask
covers.


## Licence

AGPL-3.0, because the detector is YOLOv8. See `LICENSE` and `THIRD_PARTY.md`.
