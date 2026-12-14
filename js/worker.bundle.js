(() => {
  // frontend/js/config.js
  var SETTINGS = {
    faceScore: 0.6,
    logoConf: 0.4,
    maskThreshold: 0.5,
    maskMinComponentRatio: 0.02,
    padPx: 6,
    morphKernel: 5
  };
  var LIMITS = {
    maxFileBytes: 25 * 1024 * 1024,
    maxFiles: 50,
    maxSide: 4096,
    maxPixels: 16777216,
    maxDecodePixels: 12e7
  };

  // frontend/js/nms.js
  function nms(boxes, scores, { scoreThreshold, iouThreshold, topK = 0 }) {
    const order = [];
    for (let i = 0; i < scores.length; i += 1) {
      if (scores[i] > scoreThreshold) {
        order.push(i);
      }
    }
    order.sort((a, b) => scores[b] - scores[a]);
    const candidates = topK > 0 ? order.slice(0, topK) : order;
    const kept = [];
    for (const index of candidates) {
      let keep = true;
      for (const other of kept) {
        if (iou(boxes[index], boxes[other]) > iouThreshold) {
          keep = false;
          break;
        }
      }
      if (keep) {
        kept.push(index);
      }
    }
    return kept;
  }
  function iou(a, b) {
    const areaA = (a[2] - a[0]) * (a[3] - a[1]);
    const areaB = (b[2] - b[0]) * (b[3] - b[1]);
    if (areaA + areaB <= Number.EPSILON) {
      return 0;
    }
    const width = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
    const height = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    const inter = width > 0 && height > 0 ? width * height : 0;
    return inter / (areaA + areaB - inter);
  }

  // frontend/js/imageops.js
  function resizeBilinear(src, sw, sh, dw, dh, border = "replicate") {
    const out = new Uint8ClampedArray(dw * dh * 4);
    const scaleX = sw / dw;
    const scaleY = sh / dh;
    for (let y = 0; y < dh; y += 1) {
      const fy = (y + 0.5) * scaleY - 0.5;
      const y0 = Math.floor(fy);
      const wy = fy - y0;
      for (let x = 0; x < dw; x += 1) {
        const fx = (x + 0.5) * scaleX - 0.5;
        const x0 = Math.floor(fx);
        const wx = fx - x0;
        const o = (y * dw + x) * 4;
        for (let c = 0; c < 4; c += 1) {
          const v00 = sample(src, sw, sh, x0, y0, c, border);
          const v10 = sample(src, sw, sh, x0 + 1, y0, c, border);
          const v01 = sample(src, sw, sh, x0, y0 + 1, c, border);
          const v11 = sample(src, sw, sh, x0 + 1, y0 + 1, c, border);
          out[o + c] = (v00 * (1 - wx) + v10 * wx) * (1 - wy) + (v01 * (1 - wx) + v11 * wx) * wy;
        }
      }
    }
    return out;
  }
  function sample(src, sw, sh, x, y, channel, border) {
    if (x < 0 || y < 0 || x >= sw || y >= sh) {
      if (border === "zero") {
        return 0;
      }
      x = Math.min(Math.max(x, 0), sw - 1);
      y = Math.min(Math.max(y, 0), sh - 1);
    }
    return src[(y * sw + x) * 4 + channel];
  }
  function resizeArea(src, sw, sh, dw, dh) {
    const out = new Uint8ClampedArray(dw * dh * 4);
    const scaleX = sw / dw;
    const scaleY = sh / dh;
    const row = new Float32Array(dw * 4);
    const acc = new Float32Array(dw * 4);
    for (let y = 0; y < dh; y += 1) {
      const top = y * scaleY;
      const bottom = (y + 1) * scaleY;
      acc.fill(0);
      let weightSum = 0;
      for (let sy = Math.floor(top); sy < Math.min(sh, Math.ceil(bottom)); sy += 1) {
        const weightY = Math.min(bottom, sy + 1) - Math.max(top, sy);
        if (weightY <= 0) {
          continue;
        }
        weightSum += weightY;
        row.fill(0);
        for (let x = 0; x < dw; x += 1) {
          const left = x * scaleX;
          const right = (x + 1) * scaleX;
          let wsum = 0;
          for (let sx = Math.floor(left); sx < Math.min(sw, Math.ceil(right)); sx += 1) {
            const weightX = Math.min(right, sx + 1) - Math.max(left, sx);
            if (weightX <= 0) {
              continue;
            }
            const s = (sy * sw + sx) * 4;
            const o2 = x * 4;
            row[o2] += src[s] * weightX;
            row[o2 + 1] += src[s + 1] * weightX;
            row[o2 + 2] += src[s + 2] * weightX;
            row[o2 + 3] += src[s + 3] * weightX;
            wsum += weightX;
          }
          const o = x * 4;
          for (let c = 0; c < 4; c += 1) {
            acc[o + c] += row[o + c] / wsum * weightY;
          }
        }
      }
      for (let i = 0; i < dw * 4; i += 1) {
        out[y * dw * 4 + i] = acc[i] / weightSum;
      }
    }
    return out;
  }
  function resizeRgba(src, sw, sh, dw, dh) {
    if (sw === dw && sh === dh) {
      return src;
    }
    return dw <= sw && dh <= sh ? resizeArea(src, sw, sh, dw, dh) : resizeBilinear(src, sw, sh, dw, dh);
  }

  // frontend/js/logos.js
  var PAD_VALUE = 114;
  function decodeYolo(data, dims, { conf, iou: iou2, scale, padLeft, padTop, width, height }) {
    const boxes = [];
    const scores = [];
    const classes = [];
    if (dims.length === 3 && dims[2] === 6) {
      for (let i = 0; i < dims[1]; i += 1) {
        const row = i * 6;
        if (data[row + 4] > conf) {
          boxes.push([data[row], data[row + 1], data[row + 2], data[row + 3]]);
          scores.push(data[row + 4]);
          classes.push(data[row + 5]);
        }
      }
    } else {
      const channels = dims[1];
      const count = dims[2];
      for (let i = 0; i < count; i += 1) {
        let best = -1;
        let bestScore = 0;
        for (let c = 4; c < channels; c += 1) {
          const value = data[c * count + i];
          if (value > bestScore) {
            bestScore = value;
            best = c - 4;
          }
        }
        if (bestScore > conf) {
          const cx = data[i];
          const cy = data[count + i];
          const w = data[2 * count + i];
          const h = data[3 * count + i];
          boxes.push([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]);
          scores.push(bestScore);
          classes.push(best);
        }
      }
    }
    const kept = [];
    for (const cls of new Set(classes)) {
      const indexes = classes.map((c, i) => c === cls ? i : -1).filter((i) => i >= 0);
      const local = nms(indexes.map((i) => boxes[i]), indexes.map((i) => scores[i]), { scoreThreshold: conf, iouThreshold: iou2 });
      for (const k of local) {
        kept.push(indexes[k]);
      }
    }
    kept.sort((a, b) => scores[b] - scores[a]);
    return kept.map((i) => {
      const [x1, y1, x2, y2] = boxes[i];
      const box = [
        Math.max(0, Math.floor((x1 - padLeft) / scale)),
        Math.max(0, Math.floor((y1 - padTop) / scale)),
        Math.min(width, Math.ceil((x2 - padLeft) / scale)),
        Math.min(height, Math.ceil((y2 - padTop) / scale))
      ];
      return { kind: "logo", box, score: scores[i] };
    }).filter((d) => d.box[2] > d.box[0] && d.box[3] > d.box[1]);
  }
  var LogoDetector = class _LogoDetector {
    constructor(ort, session, options) {
      this.ort = ort;
      this.session = session;
      this.conf = options.conf ?? 0.4;
      this.iou = options.iou ?? 0.7;
      const meta = session.inputMetadata ? session.inputMetadata[0] : null;
      const shape = meta && meta.shape ? meta.shape : [];
      this.size = Number.isInteger(shape[2]) && shape[2] > 0 ? shape[2] : 640;
    }
    // Crea il rilevatore dal contenuto del file ONNX
    static async create(ort, modelBytes, options = {}) {
      const session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] });
      return new _LogoDetector(ort, session, options);
    }
    // Trova i loghi in un'immagine RGBA: ridimensiona con bordi grigi (letterbox) come ultralytics
    async detect(rgba, width, height) {
      const size = this.size;
      const scale = Math.min(size / width, size / height);
      const newW = Math.round(width * scale);
      const newH = Math.round(height * scale);
      const padLeft = Math.round((size - newW) / 2 - 0.1);
      const padTop = Math.round((size - newH) / 2 - 0.1);
      const pixels = resizeRgba(rgba, width, height, newW, newH);
      const plane = size * size;
      const input = new Float32Array(3 * plane).fill(PAD_VALUE / 255);
      for (let y = 0; y < newH; y += 1) {
        for (let x = 0; x < newW; x += 1) {
          const s = (y * newW + x) * 4;
          const o = (y + padTop) * size + (x + padLeft);
          input[o] = pixels[s] / 255;
          input[plane + o] = pixels[s + 1] / 255;
          input[2 * plane + o] = pixels[s + 2] / 255;
        }
      }
      const tensor = new this.ort.Tensor("float32", input, [1, 3, size, size]);
      const results = await this.session.run({ [this.session.inputNames[0]]: tensor });
      const output = results[this.session.outputNames[0]];
      return decodeYolo(output.data, output.dims, { conf: this.conf, iou: this.iou, scale, padLeft, padTop, width, height });
    }
  };

  // frontend/js/faces.js
  var STRIDES = [8, 16, 32];
  var DIVISOR = 32;
  var f32 = Math.fround;
  function clamp01(value) {
    return Math.min(Math.max(value, 0), 1);
  }
  function decodeYuNet(outputs, { inputWidth, inputHeight, scoreThreshold = 0.6, nmsThreshold = 0.3, topK = 5e3 }) {
    const padW = Math.ceil(inputWidth / DIVISOR) * DIVISOR;
    const padH = Math.ceil(inputHeight / DIVISOR) * DIVISOR;
    const threshold = f32(scoreThreshold);
    const faces = [];
    for (const stride of STRIDES) {
      const cols = Math.floor(padW / stride);
      const rows = Math.floor(padH / stride);
      const cls = outputs[`cls_${stride}`];
      const obj = outputs[`obj_${stride}`];
      const bbox = outputs[`bbox_${stride}`];
      const kps = outputs[`kps_${stride}`];
      if (!cls || !obj || !bbox || !kps) {
        throw new Error(`uscite di YuNet mancanti per lo stride ${stride}`);
      }
      if (cls.length !== rows * cols) {
        throw new Error(`griglia inattesa per lo stride ${stride}: ${cls.length} celle invece di ${rows * cols}`);
      }
      for (let r = 0; r < rows; r += 1) {
        for (let c = 0; c < cols; c += 1) {
          const idx = r * cols + c;
          const score = f32(Math.sqrt(f32(clamp01(cls[idx]) * clamp01(obj[idx]))));
          if (!(score > threshold)) {
            continue;
          }
          const cx = f32(f32(c + bbox[idx * 4]) * stride);
          const cy = f32(f32(r + bbox[idx * 4 + 1]) * stride);
          const w = f32(f32(Math.exp(bbox[idx * 4 + 2])) * stride);
          const h = f32(f32(Math.exp(bbox[idx * 4 + 3])) * stride);
          const x1 = f32(cx - f32(w / 2));
          const y1 = f32(cy - f32(h / 2));
          const landmarks = [];
          for (let n = 0; n < 5; n += 1) {
            landmarks.push(f32(f32(kps[idx * 10 + 2 * n] + c) * stride), f32(f32(kps[idx * 10 + 2 * n + 1] + r) * stride));
          }
          faces.push({ x: x1, y: y1, w, h, landmarks, score });
        }
      }
    }
    const rects = faces.map((f) => [Math.trunc(f.x), Math.trunc(f.y), Math.trunc(f.x) + Math.trunc(f.w), Math.trunc(f.y) + Math.trunc(f.h)]);
    const scores = faces.map((f) => f.score);
    const kept = nms(rects, scores, { scoreThreshold: threshold, iouThreshold: f32(nmsThreshold), topK });
    return kept.map((index) => faces[index]);
  }
  var YuNetDetector = class _YuNetDetector {
    constructor(ort, session, options) {
      this.ort = ort;
      this.session = session;
      this.scoreThreshold = options.scoreThreshold ?? 0.6;
      this.nmsThreshold = options.nmsThreshold ?? 0.3;
      this.maxSide = options.maxSide ?? 2048;
      this.inputName = session.inputNames[0];
      const meta = session.inputMetadata ? session.inputMetadata[0] : null;
      const shape = meta && meta.shape ? meta.shape : [];
      const fixedH = Number.isInteger(shape[2]) && shape[2] > 0 ? shape[2] : null;
      const fixedW = Number.isInteger(shape[3]) && shape[3] > 0 ? shape[3] : null;
      this.fixedSize = fixedH && fixedW ? { width: fixedW, height: fixedH } : null;
    }
    // Crea il rilevatore dal contenuto del file del modello
    static async create(ort, modelBytes, options = {}) {
      const session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] });
      return new _YuNetDetector(ort, session, options);
    }
    // Trova i volti in un'immagine RGBA e restituisce riquadri [x1, y1, x2, y2] in pixel dell'immagine
    async detect(rgba, width, height) {
      let scale;
      let target;
      if (this.fixedSize) {
        scale = Math.min(this.fixedSize.width / width, this.fixedSize.height / height);
        target = this.fixedSize;
      } else {
        scale = Math.min(1, this.maxSide / Math.max(width, height));
        target = null;
      }
      const resizedW = Math.max(1, Math.round(width * scale));
      const resizedH = Math.max(1, Math.round(height * scale));
      const pixels = resizeRgba(rgba, width, height, resizedW, resizedH);
      const planeW = target ? target.width : Math.ceil(resizedW / DIVISOR) * DIVISOR;
      const planeH = target ? target.height : Math.ceil(resizedH / DIVISOR) * DIVISOR;
      const input = new Float32Array(3 * planeH * planeW);
      const plane = planeH * planeW;
      for (let y = 0; y < resizedH; y += 1) {
        for (let x = 0; x < resizedW; x += 1) {
          const s = (y * resizedW + x) * 4;
          const o = y * planeW + x;
          input[o] = pixels[s + 2];
          input[plane + o] = pixels[s + 1];
          input[2 * plane + o] = pixels[s];
        }
      }
      const tensor = new this.ort.Tensor("float32", input, [1, 3, planeH, planeW]);
      const results = await this.session.run({ [this.inputName]: tensor });
      const outputs = {};
      for (const name of this.session.outputNames) {
        outputs[name] = results[name].data;
      }
      const faces = decodeYuNet(outputs, {
        inputWidth: target ? target.width : resizedW,
        inputHeight: target ? target.height : resizedH,
        scoreThreshold: this.scoreThreshold,
        nmsThreshold: this.nmsThreshold
      });
      return faces.map((face) => toDetection(face, scale, width, height));
    }
  };
  function toDetection(face, scale, width, height) {
    const x1 = Math.max(0, Math.floor(face.x / scale));
    const y1 = Math.max(0, Math.floor(face.y / scale));
    const x2 = Math.min(width, Math.ceil((face.x + face.w) / scale));
    const y2 = Math.min(height, Math.ceil((face.y + face.h) / scale));
    return { kind: "volto", box: [x1, y1, x2, y2], score: face.score, landmarks: face.landmarks.map((v) => v / scale) };
  }

  // frontend/js/png.js
  var SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];
  var KEEP = /* @__PURE__ */ new Set(["IHDR", "PLTE", "IDAT", "IEND"]);
  function readU32(bytes, offset) {
    return (bytes[offset] << 24 | bytes[offset + 1] << 16 | bytes[offset + 2] << 8 | bytes[offset + 3]) >>> 0;
  }
  function isPng(bytes) {
    return bytes.length >= 8 && SIGNATURE.every((value, index) => bytes[index] === value);
  }
  function walk(bytes, visit) {
    if (!isPng(bytes)) {
      throw new Error("il file non \xE8 un PNG valido");
    }
    let pos = 8;
    while (pos + 12 <= bytes.length) {
      const length = readU32(bytes, pos);
      const type = String.fromCharCode(bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]);
      const end = pos + 12 + length;
      if (end > bytes.length) {
        throw new Error("chunk PNG troncato");
      }
      visit(type, pos, end);
      pos = end;
      if (type === "IEND") {
        return pos < bytes.length;
      }
    }
    throw new Error("PNG senza chunk IEND");
  }
  function classifyChunk(type, bytes, start, end) {
    if (KEEP.has(type)) {
      return null;
    }
    if (type === "eXIf") return "exif";
    if (type === "iCCP") return "icc_profile";
    if (type === "caBX") return "c2pa";
    if (type === "tEXt" || type === "zTXt" || type === "iTXt") {
      let keyword = "";
      for (let i = start + 8; i < end - 4 && bytes[i] !== 0; i += 1) {
        keyword += String.fromCharCode(bytes[i]).toLowerCase();
      }
      if (keyword === "xml:com.adobe.xmp") return "xmp";
      if (keyword.includes("iptc")) return "iptc";
      if (keyword.includes("exif")) return "exif";
      return "png_text";
    }
    return `chunk_${type}`;
  }
  function scanPng(bytes) {
    const found = [];
    const trailing = walk(bytes, (type, start, end) => {
      const marker = classifyChunk(type, bytes, start, end);
      if (marker && !found.includes(marker)) {
        found.push(marker);
      }
    });
    if (trailing) {
      found.push("dati_dopo_IEND");
    }
    return found;
  }
  function stripPng(bytes) {
    const parts = [bytes.subarray(0, 8)];
    walk(bytes, (type, start, end) => {
      if (KEEP.has(type)) {
        parts.push(bytes.subarray(start, end));
      }
    });
    const out = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
    let offset = 0;
    for (const part of parts) {
      out.set(part, offset);
      offset += part.length;
    }
    return out;
  }
  function assertCleanPng(bytes) {
    const leftovers = scanPng(bytes);
    if (leftovers.length) {
      throw new Error(`metadati residui nel PNG: ${leftovers.join(", ")}`);
    }
  }

  // frontend/js/metadata.js
  function includesAscii(bytes, text, from = 0, to = bytes.length) {
    const needle = Array.from(text, (ch) => ch.charCodeAt(0));
    outer: for (let i = from; i + needle.length <= to; i += 1) {
      for (let j = 0; j < needle.length; j += 1) {
        if (bytes[i + j] !== needle[j]) {
          continue outer;
        }
      }
      return true;
    }
    return false;
  }
  function sniffFormat(bytes) {
    if (bytes.length >= 3 && bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255) return "jpeg";
    if (isPng(bytes)) return "png";
    if (bytes.length >= 12 && includesAscii(bytes, "RIFF", 0, 4) && includesAscii(bytes, "WEBP", 8, 12)) return "webp";
    return null;
  }
  function add(found, kind) {
    if (!found.includes(kind)) {
      found.push(kind);
    }
  }
  function scanJpeg(bytes, found) {
    let pos = 2;
    while (pos + 4 <= bytes.length && bytes[pos] === 255) {
      const marker = bytes[pos + 1];
      if (marker === 218 || marker === 217) break;
      if (marker === 255) {
        pos += 1;
        continue;
      }
      const length = bytes[pos + 2] << 8 | bytes[pos + 3];
      const start = pos + 4;
      const end = Math.min(bytes.length, pos + 2 + length);
      if (marker === 225) {
        if (includesAscii(bytes, "Exif", start, Math.min(end, start + 6))) add(found, "exif");
        else if (includesAscii(bytes, "http://ns.adobe.com/xap", start, Math.min(end, start + 32))) add(found, "xmp");
      } else if (marker === 226 && includesAscii(bytes, "ICC_PROFILE", start, Math.min(end, start + 16))) {
        add(found, "icc_profile");
      } else if (marker === 237) {
        add(found, "iptc");
      } else if (marker === 254) {
        add(found, "jpeg_comment");
      }
      pos = end;
    }
  }
  function scanWebp(bytes, found) {
    let pos = 12;
    while (pos + 8 <= bytes.length) {
      const type = String.fromCharCode(bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]);
      const size = bytes[pos + 4] | bytes[pos + 5] << 8 | bytes[pos + 6] << 16 | bytes[pos + 7] << 24;
      if (type === "EXIF") add(found, "exif");
      if (type === "XMP ") add(found, "xmp");
      if (type === "ICCP") add(found, "icc_profile");
      pos += 8 + size + size % 2;
    }
  }
  function detectMetadata(bytes) {
    const found = [];
    const format = sniffFormat(bytes);
    if (format === "jpeg") scanJpeg(bytes, found);
    if (format === "webp") scanWebp(bytes, found);
    if (format === "png") {
      let pos = 8;
      while (pos + 12 <= bytes.length) {
        const length = (bytes[pos] << 24 | bytes[pos + 1] << 16 | bytes[pos + 2] << 8 | bytes[pos + 3]) >>> 0;
        const type = String.fromCharCode(bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]);
        const end = pos + 12 + length;
        if (end > bytes.length) break;
        const marker = classifyChunk(type, bytes, pos, end);
        if (marker) add(found, marker);
        pos = end;
        if (type === "IEND") break;
      }
    }
    if (format !== "png" && includesAscii(bytes, "jumb") && includesAscii(bytes, "c2pa")) add(found, "c2pa");
    return found;
  }

  // frontend/js/metadata-values.js
  var TYPE_SIZE = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8 };
  var IFD0_TAGS = { 270: "Descrizione", 271: "Fotocamera (marca)", 272: "Modello", 305: "Software", 306: "Data di modifica", 315: "Autore", 33432: "Copyright" };
  var EXIF_TAGS = { 36867: "Data di scatto", 36868: "Data di digitalizzazione" };
  function readU(bytes, pos, size, little) {
    let value = 0;
    for (let i = 0; i < size; i += 1) {
      const byte = bytes[pos + (little ? size - 1 - i : i)];
      value = value * 256 + byte;
    }
    return value;
  }
  function readAscii(bytes, pos, length) {
    let end = pos;
    while (end < pos + length && end < bytes.length && bytes[end] !== 0) end += 1;
    return new TextDecoder("utf-8", { fatal: false }).decode(bytes.subarray(pos, end)).trim();
  }
  function readIfd(bytes, tiff, offset, little) {
    const entries = /* @__PURE__ */ new Map();
    if (offset <= 0 || tiff + offset + 2 > bytes.length) return entries;
    const count = readU(bytes, tiff + offset, 2, little);
    for (let i = 0; i < count; i += 1) {
      const at = tiff + offset + 2 + i * 12;
      if (at + 12 > bytes.length) break;
      const tag = readU(bytes, at, 2, little);
      const type = readU(bytes, at + 2, 2, little);
      const num = readU(bytes, at + 4, 4, little);
      const size = (TYPE_SIZE[type] || 0) * num;
      const pos = size <= 4 ? at + 8 : tiff + readU(bytes, at + 8, 4, little);
      entries.set(tag, { type, count: num, pos, size });
    }
    return entries;
  }
  function rational(bytes, pos, little) {
    const num = readU(bytes, pos, 4, little);
    const den = readU(bytes, pos + 4, 4, little) || 1;
    return num / den;
  }
  function gpsCoordinate(bytes, entry, ref, little) {
    if (!entry || entry.type !== 5 || entry.count < 3) return null;
    const degrees = rational(bytes, entry.pos, little);
    const minutes = rational(bytes, entry.pos + 8, little);
    const seconds = rational(bytes, entry.pos + 16, little);
    const value = degrees + minutes / 60 + seconds / 3600;
    return ref === "S" || ref === "W" ? -value : value;
  }
  function readExif(bytes, start, end, values) {
    if (readAscii(bytes, start, 4) !== "Exif") return;
    const tiff = start + 6;
    const little = bytes[tiff] === 73;
    const ifd0 = readIfd(bytes, tiff, readU(bytes, tiff + 4, 4, little), little);
    for (const [tag, label] of Object.entries(IFD0_TAGS)) {
      const entry = ifd0.get(Number(tag));
      if (entry && entry.type === 2) values.push({ label, value: readAscii(bytes, entry.pos, entry.size) });
    }
    const exifPointer = ifd0.get(34665);
    if (exifPointer) {
      const exifIfd = readIfd(bytes, tiff, readU(bytes, exifPointer.pos, 4, little), little);
      for (const [tag, label] of Object.entries(EXIF_TAGS)) {
        const entry = exifIfd.get(Number(tag));
        if (entry && entry.type === 2) values.push({ label, value: readAscii(bytes, entry.pos, entry.size) });
      }
    }
    const gpsPointer = ifd0.get(34853);
    if (gpsPointer) {
      const gps = readIfd(bytes, tiff, readU(bytes, gpsPointer.pos, 4, little), little);
      const latRef = gps.get(1);
      const lonRef = gps.get(3);
      const lat = gpsCoordinate(bytes, gps.get(2), latRef ? readAscii(bytes, latRef.pos, 2) : "N", little);
      const lon = gpsCoordinate(bytes, gps.get(4), lonRef ? readAscii(bytes, lonRef.pos, 2) : "E", little);
      if (lat !== null && lon !== null) {
        values.push({ label: "Posizione GPS", value: `${lat.toFixed(5)}, ${lon.toFixed(5)}` });
      }
    }
  }
  function readJpegSegments(bytes, values) {
    let pos = 2;
    while (pos + 4 <= bytes.length && bytes[pos] === 255) {
      const marker = bytes[pos + 1];
      if (marker === 218 || marker === 217) break;
      const length = bytes[pos + 2] << 8 | bytes[pos + 3];
      const start = pos + 4;
      const end = Math.min(bytes.length, pos + 2 + length);
      if (marker === 225) {
        if (readAscii(bytes, start, 4) === "Exif") readExif(bytes, start, end, values);
        else if (readAscii(bytes, start, 28).startsWith("http://ns.adobe.com/xap")) {
          values.push({ label: "XMP", value: "presente (contenuto non mostrato)" });
        }
      } else if (marker === 254) {
        values.push({ label: "Commento", value: readAscii(bytes, start, end - start) });
      }
      pos = end;
    }
  }
  function readPngText(bytes, values) {
    let pos = 8;
    while (pos + 12 <= bytes.length) {
      const length = (bytes[pos] << 24 | bytes[pos + 1] << 16 | bytes[pos + 2] << 8 | bytes[pos + 3]) >>> 0;
      const type = readAscii(bytes, pos + 4, 4);
      const start = pos + 8;
      const end = start + length;
      if (end > bytes.length) break;
      if (type === "tEXt") {
        const sep = bytes.indexOf(0, start);
        if (sep > start && sep < end) {
          values.push({ label: readAscii(bytes, start, sep - start), value: readAscii(bytes, sep + 1, end - sep - 1) });
        }
      } else if (type === "iTXt") {
        const keyEnd = bytes.indexOf(0, start);
        if (keyEnd > start && bytes[keyEnd + 1] === 0) {
          const key = readAscii(bytes, start, keyEnd - start);
          let p = keyEnd + 3;
          p = bytes.indexOf(0, p) + 1;
          p = bytes.indexOf(0, p) + 1;
          if (p > 0 && p <= end) values.push({ label: key, value: readAscii(bytes, p, end - p) });
        }
      }
      pos = end + 4;
      if (type === "IEND") break;
    }
  }
  function readMetadataValues(bytes) {
    const values = [];
    const format = sniffFormat(bytes);
    if (format === "jpeg") readJpegSegments(bytes, values);
    if (format === "png") readPngText(bytes, values);
    return values;
  }

  // frontend/js/image-io.js
  function makeCanvas(width, height) {
    if (typeof OffscreenCanvas !== "undefined") {
      return new OffscreenCanvas(width, height);
    }
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    return canvas;
  }
  async function decodeImage(file, limits = LIMITS) {
    if (file.size > limits.maxFileBytes) {
      throw new Error(`il file supera il limite di ${Math.round(limits.maxFileBytes / 1048576)} MB`);
    }
    const bytes = new Uint8Array(await file.arrayBuffer());
    const format = sniffFormat(bytes);
    if (!format) {
      throw new Error("il file non \xE8 un'immagine JPEG, PNG o WebP");
    }
    const metadata = detectMetadata(bytes);
    const metadataValues = readMetadataValues(bytes);
    let bitmap;
    try {
      bitmap = await createImageBitmap(new Blob([bytes], { type: `image/${format}` }), { imageOrientation: "from-image" });
    } catch (error) {
      throw new Error("impossibile leggere l'immagine: il file potrebbe essere danneggiato");
    }
    const originalWidth = bitmap.width;
    const originalHeight = bitmap.height;
    if (originalWidth * originalHeight > limits.maxDecodePixels) {
      bitmap.close();
      throw new Error(`immagine troppo grande: ${originalWidth}x${originalHeight} pixel`);
    }
    const scale = Math.min(1, limits.maxSide / Math.max(originalWidth, originalHeight), Math.sqrt(limits.maxPixels / (originalWidth * originalHeight)));
    const width = Math.max(1, Math.round(originalWidth * scale));
    const height = Math.max(1, Math.round(originalHeight * scale));
    const canvas = makeCanvas(width, height);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, height);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bitmap, 0, 0, width, height);
    bitmap.close();
    const rgba = ctx.getImageData(0, 0, width, height).data;
    return { rgba, width, height, originalWidth, originalHeight, downscaled: width !== originalWidth, metadata, metadataValues, format };
  }
  async function encodePng(rgba, width, height, stripPng2, assertCleanPng2) {
    const canvas = makeCanvas(width, height);
    const ctx = canvas.getContext("2d");
    ctx.putImageData(new ImageData(rgba, width, height), 0, 0);
    const blob = canvas.convertToBlob ? await canvas.convertToBlob({ type: "image/png" }) : await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    const clean = stripPng2(new Uint8Array(await blob.arrayBuffer()));
    assertCleanPng2(clean);
    return new Blob([clean], { type: "image/png" });
  }

  // frontend/js/mask-ops.js
  function windowFilter(src, w, h, radius, mode) {
    const horizontal = new Uint8Array(w * h);
    for (let y = 0; y < h; y += 1) {
      const row = y * w;
      let count = 0;
      for (let x = 0; x <= Math.min(radius, w - 1); x += 1) {
        count += src[row + x];
      }
      for (let x = 0; x < w; x += 1) {
        const size = Math.min(x + radius, w - 1) - Math.max(x - radius, 0) + 1;
        horizontal[row + x] = mode === "dilate" ? count > 0 ? 1 : 0 : count === size ? 1 : 0;
        if (x + radius + 1 < w) {
          count += src[row + x + radius + 1];
        }
        if (x - radius >= 0) {
          count -= src[row + x - radius];
        }
      }
    }
    const out = new Uint8Array(w * h);
    const counts = new Int32Array(w);
    for (let y = 0; y <= Math.min(radius, h - 1); y += 1) {
      for (let x = 0; x < w; x += 1) {
        counts[x] += horizontal[y * w + x];
      }
    }
    for (let y = 0; y < h; y += 1) {
      const size = Math.min(y + radius, h - 1) - Math.max(y - radius, 0) + 1;
      for (let x = 0; x < w; x += 1) {
        out[y * w + x] = mode === "dilate" ? counts[x] > 0 ? 1 : 0 : counts[x] === size ? 1 : 0;
      }
      if (y + radius + 1 < h) {
        for (let x = 0; x < w; x += 1) {
          counts[x] += horizontal[(y + radius + 1) * w + x];
        }
      }
      if (y - radius >= 0) {
        for (let x = 0; x < w; x += 1) {
          counts[x] -= horizontal[(y - radius) * w + x];
        }
      }
    }
    return out;
  }
  function closeSquare(mask, w, h, kernel) {
    const radius = Math.floor(kernel / 2);
    return windowFilter(windowFilter(mask, w, h, radius, "dilate"), w, h, radius, "erode");
  }
  function findRoot(parent, label) {
    let root = label;
    while (parent[root] !== root) {
      root = parent[root];
    }
    while (parent[label] !== root) {
      const next = parent[label];
      parent[label] = root;
      label = next;
    }
    return root;
  }
  function keepLargeComponents(mask, w, h, minRatio) {
    const labels = new Int32Array(w * h);
    const parent = new Int32Array(Math.ceil(w / 2) * Math.ceil(h / 2) + 2);
    let next = 1;
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const i = y * w + x;
        if (!mask[i]) {
          continue;
        }
        const neighbours = [];
        if (x > 0 && labels[i - 1]) neighbours.push(labels[i - 1]);
        if (y > 0) {
          if (x > 0 && labels[i - w - 1]) neighbours.push(labels[i - w - 1]);
          if (labels[i - w]) neighbours.push(labels[i - w]);
          if (x < w - 1 && labels[i - w + 1]) neighbours.push(labels[i - w + 1]);
        }
        if (neighbours.length === 0) {
          parent[next] = next;
          labels[i] = next;
          next += 1;
        } else {
          let smallest = findRoot(parent, neighbours[0]);
          for (let n = 1; n < neighbours.length; n += 1) {
            const root = findRoot(parent, neighbours[n]);
            if (root < smallest) smallest = root;
          }
          labels[i] = smallest;
          for (const neighbour of neighbours) {
            parent[findRoot(parent, neighbour)] = smallest;
          }
        }
      }
    }
    if (next === 1) {
      return mask;
    }
    const areas = new Float64Array(next);
    for (let i = 0; i < labels.length; i += 1) {
      if (labels[i]) {
        const root = findRoot(parent, labels[i]);
        labels[i] = root;
        areas[root] += 1;
      }
    }
    let largest = 0;
    for (let label = 1; label < next; label += 1) {
      largest = Math.max(largest, areas[label]);
    }
    const out = new Uint8Array(w * h);
    for (let i = 0; i < labels.length; i += 1) {
      if (labels[i] && areas[labels[i]] >= largest * minRatio) {
        out[i] = 1;
      }
    }
    return out;
  }
  function thresholdUpsample(prob, pw, ph, w, h, threshold) {
    const out = new Uint8Array(w * h);
    const x0s = new Int32Array(w);
    const x1s = new Int32Array(w);
    const wxs = new Float32Array(w);
    for (let x = 0; x < w; x += 1) {
      const fx = (x + 0.5) * (pw / w) - 0.5;
      const x0 = Math.floor(fx);
      wxs[x] = fx - x0;
      x0s[x] = Math.min(Math.max(x0, 0), pw - 1);
      x1s[x] = Math.min(Math.max(x0 + 1, 0), pw - 1);
    }
    for (let y = 0; y < h; y += 1) {
      const fy = (y + 0.5) * (ph / h) - 0.5;
      const y0 = Math.floor(fy);
      const wy = fy - y0;
      const r0 = Math.min(Math.max(y0, 0), ph - 1) * pw;
      const r1 = Math.min(Math.max(y0 + 1, 0), ph - 1) * pw;
      for (let x = 0; x < w; x += 1) {
        const wx = wxs[x];
        const top = prob[r0 + x0s[x]] * (1 - wx) + prob[r0 + x1s[x]] * wx;
        const bottom = prob[r1 + x0s[x]] * (1 - wx) + prob[r1 + x1s[x]] * wx;
        out[y * w + x] = top * (1 - wy) + bottom * wy >= threshold ? 1 : 0;
      }
    }
    return out;
  }
  function buildSubjectMask(binary, w, h, { morphKernel = 5, minComponentRatio = 0.02 } = {}) {
    let any = false;
    for (let i = 0; i < binary.length; i += 1) {
      if (binary[i]) {
        any = true;
        break;
      }
    }
    if (!any) {
      return { mask: binary, empty: true };
    }
    const closed = closeSquare(binary, w, h, morphKernel);
    return { mask: keepLargeComponents(closed, w, h, minComponentRatio), empty: false };
  }
  function centerInsideMask(box, mask, w, h) {
    const cx = Math.min(Math.max(Math.floor((box[0] + box[2]) / 2), 0), w - 1);
    const cy = Math.min(Math.max(Math.floor((box[1] + box[3]) / 2), 0), h - 1);
    return mask[cy * w + cx] === 1;
  }

  // frontend/js/redact.js
  function expandBox(box, pad, width, height) {
    return [Math.max(0, box[0] - pad), Math.max(0, box[1] - pad), Math.min(width, box[2] + pad), Math.min(height, box[3] + pad)];
  }
  function redactInPlace(rgba, width, height, mask, boxes, pad) {
    let backgroundPx = 0;
    if (mask) {
      for (let i = 0; i < mask.length; i += 1) {
        if (mask[i] === 0) {
          const o = i * 4;
          rgba[o] = 0;
          rgba[o + 1] = 0;
          rgba[o + 2] = 0;
          backgroundPx += 1;
        }
      }
    }
    for (const box of boxes) {
      const [x1, y1, x2, y2] = expandBox(box, pad, width, height);
      for (let y = y1; y < y2; y += 1) {
        for (let x = x1; x < x2; x += 1) {
          const o = (y * width + x) * 4;
          rgba[o] = 0;
          rgba[o + 1] = 0;
          rgba[o + 2] = 0;
        }
      }
    }
    return backgroundPx;
  }

  // frontend/js/pipeline.js
  var STATUS = { OK: "ok", NO_SUBJECT: "nessun_soggetto", REVIEW: "da_rivedere", ERROR: "errore" };
  var RedactionPipeline = class {
    constructor({ segmenter, faceDetector, logoDetector, phaseErrors = {}, segmenterError = null, settings = SETTINGS, limits = LIMITS }) {
      this.segmenter = segmenter;
      this.faceDetector = faceDetector;
      this.logoDetector = logoDetector;
      this.phaseErrors = phaseErrors;
      this.segmenterError = segmenterError;
      this.settings = settings;
      this.limits = limits;
    }
    // Elabora un file e restituisce sempre un risultato (anche in caso di errore) con il PNG finale se disponibile
    async process(file, options = {}) {
      const redactBackground = options.redactBackground === true;
      const manualBoxes = Array.isArray(options.manualBoxes) ? options.manualBoxes : [];
      const started = performance.now();
      const result = {
        input: file.name,
        status: STATUS.OK,
        detections: { volto: 0, logo: 0, manuale: 0 },
        detectionDetails: [],
        backgroundRedactedPx: 0,
        metadataRemoved: [],
        metadataOriginal: [],
        metadataOutput: [],
        errors: [],
        width: 0,
        height: 0,
        originalWidth: 0,
        originalHeight: 0,
        downscaled: false,
        elapsedMs: 0
      };
      let blob = null;
      try {
        blob = await this.run(file, result, redactBackground, manualBoxes);
        if (blob) {
          result.metadataOutput = readMetadataValues(new Uint8Array(await blob.arrayBuffer()));
        }
      } catch (error) {
        result.status = STATUS.ERROR;
        result.errors.push(error && error.message ? error.message : String(error));
        blob = null;
      }
      result.elapsedMs = Math.round(performance.now() - started);
      return { result, blob };
    }
    // Passi dell'algoritmo, nello stesso ordine della versione Python
    async run(file, result, redactBackground, manualBoxes = []) {
      const image = await decodeImage(file, this.limits);
      const { rgba, width, height } = image;
      result.metadataRemoved = image.metadata;
      result.metadataOriginal = image.metadataValues;
      Object.assign(result, {
        width,
        height,
        originalWidth: image.originalWidth,
        originalHeight: image.originalHeight,
        downscaled: image.downscaled
      });
      if (!this.segmenter) {
        throw new Error(this.segmenterError || "segmentazione non disponibile");
      }
      const subject = await this.segmenter.segment(rgba, width, height);
      const manual = this.manualRegions(manualBoxes, width, height, result);
      if (subject.empty) {
        result.status = STATUS.NO_SUBJECT;
        redactInPlace(rgba, width, height, null, manual, this.settings.padPx);
        return encodePng(rgba, width, height, stripPng, assertCleanPng);
      }
      const redactions = [];
      for (const face of await this.runDetector("volto", this.faceDetector, image, result)) {
        const inside = centerInsideMask(face.box, subject.mask, width, height);
        this.record(result, face, !inside);
        if (!inside) {
          redactions.push(face.box);
        }
      }
      for (const logo of await this.runDetector("logo", this.logoDetector, image, result)) {
        this.record(result, logo, true);
        redactions.push(logo.box);
      }
      for (const box of manual) {
        this.record(result, { kind: "manuale", box, score: 1 }, true);
        redactions.push(box);
      }
      const backgroundMask = redactBackground ? subject.mask : null;
      result.backgroundRedactedPx = redactInPlace(rgba, width, height, backgroundMask, redactions, this.settings.padPx);
      const blob = await encodePng(rgba, width, height, stripPng, assertCleanPng);
      await this.verify(rgba, width, height, subject.mask, result);
      return blob;
    }
    // Converte i rettangoli scelti dall'utente (0..1) in pixel dell'immagine, scartando quelli vuoti
    manualRegions(boxes, width, height, result) {
      const regions = [];
      for (const b of boxes) {
        if (!Array.isArray(b) || b.length !== 4 || b.some((v) => typeof v !== "number" || !Number.isFinite(v))) continue;
        const x1 = Math.max(0, Math.min(width, Math.round(Math.min(b[0], b[2]) * width)));
        const y1 = Math.max(0, Math.min(height, Math.round(Math.min(b[1], b[3]) * height)));
        const x2 = Math.max(0, Math.min(width, Math.round(Math.max(b[0], b[2]) * width)));
        const y2 = Math.max(0, Math.min(height, Math.round(Math.max(b[1], b[3]) * height)));
        if (x2 > x1 && y2 > y1) regions.push([x1, y1, x2, y2]);
      }
      return regions;
    }
    // Lancia un rilevatore: un suo errore viene registrato e la fase saltata
    async runDetector(kind, detector, image, result) {
      if (!detector) {
        if (this.phaseErrors[kind]) {
          this.flagReview(result, `${kind}: fase saltata (${this.phaseErrors[kind]})`);
        }
        return [];
      }
      try {
        return await detector.detect(image.rgba, image.width, image.height);
      } catch (error) {
        this.flagReview(result, `${kind}: errore del rilevatore (${error.message})`);
        return [];
      }
    }
    // Annota un rilevamento e aggiorna i conteggi di quelli oscurati
    record(result, detection, redacted) {
      result.detectionDetails.push({ kind: detection.kind, box: detection.box, score: Math.round(detection.score * 1e4) / 1e4, redacted });
      if (redacted) {
        result.detections[detection.kind] += 1;
      }
    }
    // Segna il file come da rivedere e registra il motivo
    flagReview(result, message) {
      result.errors.push(message);
      if (result.status === STATUS.OK) {
        result.status = STATUS.REVIEW;
      }
    }
    // Rilancia il rilevatore di volti sull'immagine già oscurata: ogni volto fuori dal soggetto va rivisto
    async verify(rgba, width, height, mask, result) {
      if (!this.faceDetector) {
        return;
      }
      try {
        const found = await this.faceDetector.detect(rgba, width, height);
        const leftovers = found.filter((face) => !centerInsideMask(face.box, mask, width, height));
        if (leftovers.length) {
          this.flagReview(
            result,
            leftovers.length === 1 ? "1 volto non coperto \xE8 ancora rilevabile nell'output" : `${leftovers.length} volti non coperti sono ancora rilevabili nell'output`
          );
        }
      } catch (error) {
        this.flagReview(result, `verifica finale dei volti non riuscita (${error.message})`);
      }
    }
  };

  // frontend/js/segmentation.js
  var MODEL_SIZE = 256;
  function toModelInput(rgba, width, height) {
    const input = new Float32Array(MODEL_SIZE * MODEL_SIZE * 3);
    const scaleX = width / MODEL_SIZE;
    const scaleY = height / MODEL_SIZE;
    const at = (x, y, c) => x < 0 || y < 0 || x >= width || y >= height ? 0 : rgba[(y * width + x) * 4 + c];
    for (let y = 0; y < MODEL_SIZE; y += 1) {
      const fy = (y + 0.5) * scaleY - 0.5;
      const y0 = Math.floor(fy);
      const wy = fy - y0;
      for (let x = 0; x < MODEL_SIZE; x += 1) {
        const fx = (x + 0.5) * scaleX - 0.5;
        const x0 = Math.floor(fx);
        const wx = fx - x0;
        for (let c = 0; c < 3; c += 1) {
          const value = (at(x0, y0, c) * (1 - wx) + at(x0 + 1, y0, c) * wx) * (1 - wy) + (at(x0, y0 + 1, c) * (1 - wx) + at(x0 + 1, y0 + 1, c) * wx) * wy;
          input[(y * MODEL_SIZE + x) * 3 + c] = Math.round(value) / 255;
        }
      }
    }
    return input;
  }
  var SubjectSegmenter = class _SubjectSegmenter {
    constructor(litert, model, settings) {
      this.litert = litert;
      this.model = model;
      this.settings = settings;
    }
    // Carica il runtime LiteRT e compila il modello dal suo contenuto
    static async create(litert, wasmDirUrl, modelBytes, settings) {
      if (typeof self !== "undefined" && typeof self.importScripts === "function") {
        self.Module = { locateFile: (name) => new URL(name, wasmDirUrl).href };
      }
      await litert.loadLiteRt(wasmDirUrl);
      const model = await litert.loadAndCompile(modelBytes, { accelerator: "wasm" });
      return new _SubjectSegmenter(litert, model, settings);
    }
    // Restituisce la maschera del soggetto (0/1 per pixel) per un'immagine RGBA
    async segment(rgba, width, height) {
      const input = new this.litert.Tensor(toModelInput(rgba, width, height), [1, MODEL_SIZE, MODEL_SIZE, 3]);
      let probabilities;
      const outputs = await this.model.run(input);
      const first = await outputs[0].moveTo("wasm");
      probabilities = Float32Array.from(first.toTypedArray());
      first.delete();
      if (typeof outputs.delete === "function") {
        outputs.delete();
      }
      input.delete();
      const binary = thresholdUpsample(probabilities, MODEL_SIZE, MODEL_SIZE, width, height, this.settings.maskThreshold);
      return buildSubjectMask(binary, width, height, {
        morphKernel: this.settings.morphKernel,
        minComponentRatio: this.settings.maskMinComponentRatio
      });
    }
  };

  // frontend/js/models.js
  async function sha256Hex(bytes) {
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
  }
  async function fetchModel(base, entry, label) {
    const response = await fetch(new URL(entry.file, base), { cache: "force-cache" });
    if (!response.ok) {
      throw new Error(`${label}: download non riuscito (${response.status})`);
    }
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (entry.sha256) {
      const actual = await sha256Hex(bytes);
      if (actual !== entry.sha256) {
        throw new Error(`${label}: controllo di integrit\xE0 fallito (checksum diverso da quello atteso)`);
      }
    }
    return bytes;
  }
  async function loadOrt(base) {
    const ort = await import(new URL("vendor/ort/ort.wasm.min.mjs", base).href);
    ort.env.wasm.wasmPaths = new URL("vendor/ort/", base).href;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    return ort;
  }
  async function createEngine(onProgress, base) {
    const manifestResponse = await fetch(new URL("model-manifest.json", base), { cache: "no-cache" });
    if (!manifestResponse.ok) {
      throw new Error("manifest dei modelli non trovato");
    }
    const manifest = await manifestResponse.json();
    const phaseErrors = {};
    const skipped = [];
    let segmenter = null;
    let segmenterError = null;
    let faceDetector = null;
    let logoDetector = null;
    let ort = null;
    onProgress({ stage: "segmentation", message: "Preparo il modello di segmentazione" });
    try {
      const bytes = await fetchModel(base, manifest.models.segmentation, "segmentazione");
      const litert = await import(new URL("vendor/litert/litert.js", base).href);
      segmenter = await SubjectSegmenter.create(litert, new URL("vendor/litert/", base).href, bytes, SETTINGS);
    } catch (error) {
      segmenterError = `segmentazione non disponibile: ${error.message}`;
    }
    const faces = manifest.models.faces;
    if (faces) {
      onProgress({ stage: "faces", message: "Preparo il rilevatore di volti" });
      try {
        const bytes = await fetchModel(base, faces, "volti");
        ort = ort || await loadOrt(base);
        faceDetector = await YuNetDetector.create(ort, bytes, { scoreThreshold: SETTINGS.faceScore });
      } catch (error) {
        phaseErrors.volto = error.message;
        skipped.push({ phase: "volto", reason: error.message });
      }
    } else {
      phaseErrors.volto = "modello YuNet non presente nel sito";
      skipped.push({ phase: "volto", reason: phaseErrors.volto });
    }
    const logos = manifest.models.logos;
    if (logos) {
      onProgress({ stage: "logos", message: "Preparo il rilevatore di loghi" });
      try {
        const bytes = await fetchModel(base, logos, "loghi");
        ort = ort || await loadOrt(base);
        logoDetector = await LogoDetector.create(ort, bytes, { conf: SETTINGS.logoConf });
      } catch (error) {
        phaseErrors.logo = error.message;
        skipped.push({ phase: "logo", reason: error.message });
      }
    } else {
      skipped.push({ phase: "logo", reason: "nessun modello di loghi presente (vedi training/README.md)" });
    }
    const pipeline = new RedactionPipeline({ segmenter, faceDetector, logoDetector, phaseErrors, segmenterError });
    return {
      pipeline,
      capabilities: {
        segmentation: Boolean(segmenter),
        faces: Boolean(faceDetector),
        logos: Boolean(logoDetector),
        skipped,
        segmenterError,
        models: manifest.models
      }
    };
  }

  // frontend/js/worker.js
  var engine = null;
  self.onmessage = async (event) => {
    const message = event.data;
    if (message.type === "init") {
      try {
        engine = await createEngine((progress) => self.postMessage({ type: "progress", ...progress }), new URL("../", self.location.href));
        self.postMessage({ type: "ready", capabilities: engine.capabilities });
      } catch (error) {
        self.postMessage({ type: "fatal", message: error.message });
      }
    } else if (message.type === "process") {
      try {
        const options = { redactBackground: message.redactBackground === true, manualBoxes: Array.isArray(message.manualBoxes) ? message.manualBoxes : [] };
        const { result, blob } = await engine.pipeline.process(message.file, options);
        self.postMessage({ type: "done", id: message.id, result, blob });
      } catch (error) {
        self.postMessage({ type: "done", id: message.id, result: { status: "errore", errors: [error.message], detections: {}, metadataRemoved: [] }, blob: null });
      }
    }
  };
})();
