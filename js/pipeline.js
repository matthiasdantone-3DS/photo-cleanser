import { LIMITS, SETTINGS } from "./config.js";
import { decodeImage, encodePng } from "./image-io.js";
import { centerInsideMask } from "./mask-ops.js";
import { assertCleanPng, stripPng } from "./png.js";
import { redactInPlace } from "./redact.js";
import { readMetadataValues } from "./metadata-values.js";

export const STATUS = { OK: "ok", NO_SUBJECT: "nessun_soggetto", REVIEW: "da_rivedere", ERROR: "errore" };

// Pipeline completa nel browser: lettura, segmentazione, rilevamento, oscuramento, verifica, PNG pulito
export class RedactionPipeline {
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
      elapsedMs: 0,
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
      downscaled: image.downscaled,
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
    // Lo sfondo viene oscurato solo se richiesto: altrimenti la maschera è null e i suoi pixel restano invariati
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
    result.detectionDetails.push({ kind: detection.kind, box: detection.box, score: Math.round(detection.score * 10000) / 10000, redacted });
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
          leftovers.length === 1
            ? "1 volto non coperto è ancora rilevabile nell'output"
            : `${leftovers.length} volti non coperti sono ancora rilevabili nell'output`
        );
      }
    } catch (error) {
      this.flagReview(result, `verifica finale dei volti non riuscita (${error.message})`);
    }
  }
}
