/* YOLOv8n-seg in the browser, via ONNX Runtime Web.
 *
 * Detection runs here rather than on a server because the alternative is
 * uploading a video's worth of frames to get back a video's worth of frames.
 * Everything this app does happens on the machine it is opened on.
 *
 * The segmentation model rather than the plain detector, and the difference
 * is the whole point of the app. Plain YOLO gives a BOX. Removal fills
 * whatever the mask covers, so a box means deleting a rectangle of background
 * the object was never standing in front of -- the window beside a person's
 * head, the floor either side of their legs -- and then asking the fill to
 * invent detail that was sitting right there in the source. The -seg variant
 * costs one extra head and about a megabyte and answers with an outline.
 *
 * Two outputs, and they only make sense together:
 *
 *   output0  [1, 116, 8400]  per candidate box: 4 numbers of geometry, then
 *                            80 class scores, then 32 mask coefficients.
 *                            Anchor-free, so the class score IS the
 *                            confidence -- no objectness, no sigmoid to undo.
 *   output1  [1, 32, 160, 160]  32 prototype planes at a quarter resolution.
 *
 * A box's mask is the dot product of its 32 coefficients with the 32 planes,
 * through a sigmoid, cropped to the box. The crop is not optional: the dot
 * product lights up faintly all over the picture, and an uncropped mask
 * quietly erases things on the other side of the frame.
 */

const MODEL_URL = new URL("./models/yolov8n-seg.onnx", import.meta.url).href;
const INPUT_SIZE = 640;
const NUM_CLASSES = 80;
const NUM_PROTOS = 32;
const PROTO_SIZE = 160;

export const COCO_CLASSES = [
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
  "truck", "boat", "traffic light", "fire hydrant", "stop sign",
  "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
  "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
  "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
  "baseball bat", "baseball glove", "skateboard", "surfboard",
  "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
  "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
  "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
  "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
  "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
  "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
  "hair drier", "toothbrush",
];

let ort = null;
let session = null;
let backend = "";

export function backendName() {
  return backend;
}

/* Letterboxing scratch space, reused across frames. A 640x640 canvas and a
 * 1.2 M-float tensor per frame is most of a frame's budget on its own, and
 * there is only ever one detection in flight. */
const letterbox = document.createElement("canvas");
letterbox.width = INPUT_SIZE;
letterbox.height = INPUT_SIZE;
const letterboxCtx = letterbox.getContext("2d", { willReadFrequently: true });
const inputData = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);

export async function loadDetector(onProgress) {
  if (session) return session;

  onProgress?.("loading the runtime");
  ort = await import("./vendor/ort/ort.webgpu.bundle.min.mjs");
  ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
  // Threads would need SharedArrayBuffer, which needs cross-origin isolation,
  // which would mean COOP/COEP headers on every asset including the models.
  // Not worth it: WebGPU carries the load where it exists.
  ort.env.wasm.numThreads = 1;

  const providers = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
  onProgress?.(`loading yolov8n-seg (${providers[0]})`);
  session = await ort.InferenceSession.create(MODEL_URL, {
    executionProviders: providers,
    graphOptimizationLevel: "all",
  });
  backend = providers[0];
  return session;
}

/* Fit the frame into the 640-square without distorting it, and remember the
 * transform so boxes and masks can be mapped back to real pixels. */
function fitToInput(source, width, height) {
  const scale = Math.min(INPUT_SIZE / width, INPUT_SIZE / height);
  const w = Math.round(width * scale);
  const h = Math.round(height * scale);
  const dx = Math.floor((INPUT_SIZE - w) / 2);
  const dy = Math.floor((INPUT_SIZE - h) / 2);

  letterboxCtx.fillStyle = "#727272";       // ultralytics' own pad colour
  letterboxCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  letterboxCtx.drawImage(source, 0, 0, width, height, dx, dy, w, h);

  const { data } = letterboxCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const plane = INPUT_SIZE * INPUT_SIZE;
  for (let i = 0, p = 0; i < plane; i++, p += 4) {
    inputData[i] = data[p] / 255;                    // R
    inputData[plane + i] = data[p + 1] / 255;        // G
    inputData[2 * plane + i] = data[p + 2] / 255;    // B
  }
  return { scale, dx, dy };
}

function iou(a, b) {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const overlap = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (overlap <= 0) return 0;
  return overlap / (a.w * a.h + b.w * b.h - overlap);
}

/* Class-wise NMS: a person standing in front of a car should keep both, so
 * suppression only ever compares detections of the same class. */
function suppress(boxes, threshold) {
  const kept = [];
  boxes.sort((a, b) => b.conf - a.conf);
  for (const box of boxes) {
    if (!kept.some((k) => k.classId === box.classId && iou(k, box) > threshold)) {
      kept.push(box);
    }
  }
  return kept;
}

/* Grow the mask outwards by stamping it around a small circle.
 *
 * A segmentation outline lands a pixel or two INSIDE the true edge, and it
 * has no opinion at all about what is attached to an object: motion blur, the
 * colour bleeding off a shoulder, a contact shadow on the floor. Leave those
 * and the fill closes around a faint outline of what was removed, which reads
 * worse than not having bothered.
 *
 * The shape must be on the ALPHA channel for this to work. Eight overlapping
 * draws only union where what is being drawn is transparent outside the
 * shape; stamp an opaque background eight times and each offset copy paints
 * out the one before it. */
function dilate(shape, radius) {
  if (radius < 1) return shape;
  const grown = document.createElement("canvas");
  grown.width = shape.width;
  grown.height = shape.height;
  const ctx = grown.getContext("2d");
  for (let a = 0; a < 8; a++) {
    const angle = a * Math.PI / 4;
    ctx.drawImage(shape, Math.round(Math.cos(angle) * radius),
                  Math.round(Math.sin(angle) * radius));
  }
  ctx.drawImage(shape, 0, 0);
  return grown;
}

/**
 * Find every object in one frame and build the mask that covers them.
 *
 * ONE mask for the frame, not one per object. The fill is a single pass over
 * the picture either way, and handing it every hole at once lets it see that
 * two people standing together are one gap in the background rather than two
 * -- which is what they are.
 *
 * @param source   anything drawImage accepts (a <video>, a canvas)
 * @param width    the source's real pixel width
 * @param height   the source's real pixel height
 * @param options  { conf, iouThreshold, classFilter, dilate }
 * @returns        { detections, mask } — mask is a canvas at the source's
 *                 size, WHITE where an object is
 */
export async function detectWithMask(source, width, height, options = {}) {
  const conf = options.conf ?? 0.35;
  const iouThreshold = options.iouThreshold ?? 0.45;
  const classFilter = options.classFilter ?? null;
  const grow = options.dilate ?? 6;

  const { scale, dx, dy } = fitToInput(source, width, height);
  const outputs = await session.run({
    [session.inputNames[0]]:
      new ort.Tensor("float32", inputData, [1, 3, INPUT_SIZE, INPUT_SIZE]),
  });
  const out = outputs[session.outputNames[0]];
  const data = out.data;
  const nBoxes = out.dims[2];              // 8400
  const stride = nBoxes;

  const candidates = [];
  for (let i = 0; i < nBoxes; i++) {
    let bestScore = 0;
    let bestClass = -1;
    for (let c = 0; c < NUM_CLASSES; c++) {
      const score = data[(4 + c) * stride + i];
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }
    if (bestScore < conf) continue;
    if (classFilter && !classFilter.has(bestClass)) continue;

    // Undo the letterbox: out of the 640-square, back into real pixels.
    const w = data[2 * stride + i] / scale;
    const h = data[3 * stride + i] / scale;
    const cx = (data[i] - dx) / scale;
    const cy = (data[stride + i] - dy) / scale;

    const x = Math.max(0, Math.round(cx - w / 2));
    const y = Math.max(0, Math.round(cy - h / 2));
    const boxW = Math.min(Math.round(w), width - x);
    const boxH = Math.min(Math.round(h), height - y);
    if (boxW < 4 || boxH < 4) continue;

    const coeffs = new Float32Array(NUM_PROTOS);
    for (let c = 0; c < NUM_PROTOS; c++) {
      coeffs[c] = data[(4 + NUM_CLASSES + c) * stride + i];
    }
    candidates.push({
      x, y, w: boxW, h: boxH,
      classId: bestClass,
      className: COCO_CLASSES[bestClass],
      conf: bestScore,
      coeffs,
      // The box kept in the 640-square too. The prototypes live in that frame
      // of reference, so cropping a mask to its box has to happen there.
      lb: {
        x: data[i] - w * scale / 2,
        y: data[stride + i] - h * scale / 2,
        w: w * scale,
        h: h * scale,
      },
    });
  }
  const detections = suppress(candidates, iouThreshold);

  // Built at the prototypes' own resolution and scaled up at the end.
  // Upsampling a 160-square to a 640-wide frame is coarse and it does not
  // matter: the edge is about to be grown by several pixels anyway, and
  // everything inside it is being thrown away.
  const small = document.createElement("canvas");
  small.width = PROTO_SIZE;
  small.height = PROTO_SIZE;
  const smallCtx = small.getContext("2d", { willReadFrequently: true });
  const buffer = smallCtx.createImageData(PROTO_SIZE, PROTO_SIZE);
  const pixels = buffer.data;

  if (detections.length) {
    const proto = outputs[session.outputNames[1]].data;
    const plane = PROTO_SIZE * PROTO_SIZE;
    const toProto = PROTO_SIZE / INPUT_SIZE;
    for (const det of detections) {
      const x0 = Math.max(0, Math.floor(det.lb.x * toProto));
      const y0 = Math.max(0, Math.floor(det.lb.y * toProto));
      const x1 = Math.min(PROTO_SIZE, Math.ceil((det.lb.x + det.lb.w) * toProto));
      const y1 = Math.min(PROTO_SIZE, Math.ceil((det.lb.y + det.lb.h) * toProto));
      const coeffs = det.coeffs;
      for (let py = y0; py < y1; py++) {
        for (let px = x0; px < x1; px++) {
          const at = py * PROTO_SIZE + px;
          let sum = 0;
          for (let c = 0; c < NUM_PROTOS; c++) {
            sum += coeffs[c] * proto[c * plane + at];
          }
          if (sum > 0) {                    // sigmoid(sum) > 0.5
            const p = at * 4;
            pixels[p] = 255;
            pixels[p + 1] = 255;
            pixels[p + 2] = 255;
            pixels[p + 3] = 255;
          }
        }
      }
    }
  }
  smallCtx.putImageData(buffer, 0, 0);

  // Out of the letterbox and back to real pixels, alpha still carrying the
  // shape so dilation can union properly.
  const toProto = PROTO_SIZE / INPUT_SIZE;
  const shape = document.createElement("canvas");
  shape.width = width;
  shape.height = height;
  shape.getContext("2d").drawImage(
    small,
    dx * toProto, dy * toProto,
    width * scale * toProto, height * scale * toProto,
    0, 0, width, height);

  const grown = dilate(shape, Math.round(grow));

  const mask = document.createElement("canvas");
  mask.width = width;
  mask.height = height;
  const maskCtx = mask.getContext("2d");
  maskCtx.fillStyle = "#000000";
  maskCtx.fillRect(0, 0, width, height);
  maskCtx.drawImage(grown, 0, 0);

  return { detections, mask };
}
