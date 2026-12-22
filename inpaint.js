/* MI-GAN in the browser, via ONNX Runtime Web.
 *
 * Give it a picture and a mask and it returns the picture with everything the
 * mask covered replaced by whatever the surroundings imply should be there.
 * No prompt, no text encoder, 27 MB. It is a generative adversarial network
 * built for phones, which is exactly the shape of the problem here: one model
 * download against a video's worth of frames that would otherwise be uploaded
 * and downloaded again.
 *
 * The exported pipeline is unusually easy to drive -- uint8 in, uint8 out,
 * any size, and it composites the result back over the original itself, so
 * there is no normalisation to get wrong and no blending to do afterwards.
 * Two things still have to be right, and both fail quietly rather than
 * loudly:
 *
 *   POLARITY IS INVERTED from every other mask in this app. Ours are white
 *   where the object is; MI-GAN wants BLACK where the object is and white
 *   everywhere it should keep. Hand it ours unchanged and it does not error:
 *   it cheerfully repaints the entire background and leaves the object
 *   untouched, which looks like a broken mask rather than a flipped one.
 *   Measured on a test frame, the right way round changes 50.1 of 255 inside
 *   the mask and 0.06 outside it.
 *
 *   BOTH SIDES MUST DIVIDE BY 8. The generator halves its resolution three
 *   times, so an odd width does not warn, it throws. The frame is padded by
 *   reflection to the next multiple and the padding is cut off the result.
 *
 * On backends: WebGPU is four times faster than WASM here -- 289 ms against
 * 1163 ms for one 640x360 fill on an M1 Pro -- and the fill is the slowest
 * thing in a render either way. The WASM fallback is kept because the model
 * does run without a GPU, but a machine that lands on it is in for a wait,
 * which is why the backend is shown in the UI rather than hidden.
 *
 * Worth knowing before blaming the model for the speed: packing a canvas into
 * planar uint8 and unpacking the result is roughly another 300 ms of plain
 * JavaScript over a quarter of a million pixels, on top of the 289.
 */

const MODEL_URL = new URL("./models/migan_pipeline.onnx", import.meta.url).href;

/* The generator downsamples three times. */
const SIZE_MULTIPLE = 8;

let ort = null;
let session = null;
let backend = "";

export function inpaintBackendName() {
  return backend;
}

export async function loadInpainter(onProgress) {
  if (session) return session;

  onProgress?.("loading the runtime");
  // The same build the detector uses, and the same module instance: importing
  // it twice would be a second 21 MB of WASM for no reason.
  ort = await import("./vendor/ort/ort.webgpu.bundle.min.mjs");
  ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
  ort.env.wasm.numThreads = 1;

  const attempts = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
  let lastError = null;
  for (const provider of attempts) {
    try {
      onProgress?.(`loading mi-gan (${provider})`);
      session = await ort.InferenceSession.create(MODEL_URL, {
        executionProviders: [provider],
        graphOptimizationLevel: "all",
      });
      backend = provider;
      return session;
    } catch (err) {
      lastError = err;      // try the next one; only the last is worth telling
    }
  }
  throw new Error(
    `the inpainting model would not load — ${lastError?.message || lastError}`);
}

/* Reflect the edges outwards to the next multiple of 8.
 *
 * Reflection rather than black, because the padding is real input to a
 * convolution and a hard black border bleeds a dark edge several pixels into
 * the picture. The mask is padded WHITE (keep), so nothing in the padding is
 * ever treated as a hole. */
function pad(source, width, height, whiteBackground) {
  const padW = (SIZE_MULTIPLE - (width % SIZE_MULTIPLE)) % SIZE_MULTIPLE;
  const padH = (SIZE_MULTIPLE - (height % SIZE_MULTIPLE)) % SIZE_MULTIPLE;
  if (!padW && !padH) return { canvas: source, padW: 0, padH: 0 };

  const padded = document.createElement("canvas");
  padded.width = width + padW;
  padded.height = height + padH;
  const ctx = padded.getContext("2d", { willReadFrequently: true });
  if (whiteBackground) {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, padded.width, padded.height);
  }
  ctx.drawImage(source, 0, 0);
  if (padW) {
    ctx.save();
    ctx.translate(width * 2 + padW, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(source, width - padW, 0, padW, height, width, 0, padW, height);
    ctx.restore();
  }
  if (padH) {
    ctx.save();
    ctx.translate(0, height * 2 + padH);
    ctx.scale(1, -1);
    ctx.drawImage(padded, 0, height - padH, padded.width, padH,
                  0, height, padded.width, padH);
    ctx.restore();
  }
  return { canvas: padded, padW, padH };
}

/**
 * Remove everything the mask covers from one frame.
 *
 * @param frame   a canvas holding the picture
 * @param mask    a canvas the same size, WHITE where the object is —
 *                this function flips it to MI-GAN's convention on the way in
 * @param width   frame width in pixels
 * @param height  frame height in pixels
 * @returns       a new canvas of the same size, object gone
 */
export async function inpaintFrame(frame, mask, width, height) {
  if (!session) throw new Error("loadInpainter() has not been awaited");

  const padded = pad(frame, width, height, false);
  const paddedMask = pad(mask, width, height, true);
  const w = padded.canvas.width;
  const h = padded.canvas.height;
  const plane = w * h;

  const rgba = padded.canvas
    .getContext("2d", { willReadFrequently: true })
    .getImageData(0, 0, w, h).data;
  const maskRgba = paddedMask.canvas
    .getContext("2d", { willReadFrequently: true })
    .getImageData(0, 0, w, h).data;

  // Planar CHW, and the polarity flipped in the same pass over the pixels.
  const image = new Uint8Array(3 * plane);
  const holes = new Uint8Array(plane);
  for (let i = 0, p = 0; i < plane; i++, p += 4) {
    image[i] = rgba[p];
    image[plane + i] = rgba[p + 1];
    image[2 * plane + i] = rgba[p + 2];
    holes[i] = maskRgba[p] > 127 ? 0 : 255;      // white object -> black hole
  }

  const outputs = await session.run({
    image: new ort.Tensor("uint8", image, [1, 3, h, w]),
    mask: new ort.Tensor("uint8", holes, [1, 1, h, w]),
  });
  const result = outputs[session.outputNames[0]].data;

  const out = document.createElement("canvas");
  out.width = width;
  out.height = height;
  const outCtx = out.getContext("2d", { willReadFrequently: true });
  const picture = outCtx.createImageData(w, h);
  const dst = picture.data;
  for (let i = 0, p = 0; i < plane; i++, p += 4) {
    dst[p] = result[i];
    dst[p + 1] = result[plane + i];
    dst[p + 2] = result[2 * plane + i];
    dst[p + 3] = 255;
  }
  if (padded.padW || padded.padH) {
    const scratch = document.createElement("canvas");
    scratch.width = w;
    scratch.height = h;
    scratch.getContext("2d").putImageData(picture, 0, 0);
    outCtx.drawImage(scratch, 0, 0, width, height, 0, 0, width, height);
  } else {
    outCtx.putImageData(picture, 0, 0);
  }
  return out;
}
