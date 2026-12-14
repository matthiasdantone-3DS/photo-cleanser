import { sniffFormat } from "./metadata.js";

const TYPE_SIZE = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8 };
const IFD0_TAGS = { 0x010e: "Descrizione", 0x010f: "Fotocamera (marca)", 0x0110: "Modello", 0x0131: "Software", 0x0132: "Data di modifica", 0x013b: "Autore", 0x8298: "Copyright" };
const EXIF_TAGS = { 0x9003: "Data di scatto", 0x9004: "Data di digitalizzazione" };

// Legge un intero senza segno rispettando l'ordine dei byte del file
function readU(bytes, pos, size, little) {
  let value = 0;
  for (let i = 0; i < size; i += 1) {
    const byte = bytes[pos + (little ? size - 1 - i : i)];
    value = value * 256 + byte;
  }
  return value;
}

// Legge una stringa ASCII terminata da zero
function readAscii(bytes, pos, length) {
  let end = pos;
  while (end < pos + length && end < bytes.length && bytes[end] !== 0) end += 1;
  return new TextDecoder("utf-8", { fatal: false }).decode(bytes.subarray(pos, end)).trim();
}

// Legge le voci di una IFD TIFF e restituisce una mappa tag -> { type, count, pos } con la posizione dei dati
function readIfd(bytes, tiff, offset, little) {
  const entries = new Map();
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

// Converte una frazione (numeratore/denominatore) in numero
function rational(bytes, pos, little) {
  const num = readU(bytes, pos, 4, little);
  const den = readU(bytes, pos + 4, 4, little) || 1;
  return num / den;
}

// Converte coordinate in gradi, primi e secondi nel valore decimale con segno
function gpsCoordinate(bytes, entry, ref, little) {
  if (!entry || entry.type !== 5 || entry.count < 3) return null;
  const degrees = rational(bytes, entry.pos, little);
  const minutes = rational(bytes, entry.pos + 8, little);
  const seconds = rational(bytes, entry.pos + 16, little);
  const value = degrees + minutes / 60 + seconds / 3600;
  return ref === "S" || ref === "W" ? -value : value;
}

// Legge i metadati EXIF di un JPEG: campi testuali, data e posizione GPS
function readExif(bytes, start, end, values) {
  if (readAscii(bytes, start, 4) !== "Exif") return;
  const tiff = start + 6;
  const little = bytes[tiff] === 0x49;
  const ifd0 = readIfd(bytes, tiff, readU(bytes, tiff + 4, 4, little), little);
  for (const [tag, label] of Object.entries(IFD0_TAGS)) {
    const entry = ifd0.get(Number(tag));
    if (entry && entry.type === 2) values.push({ label, value: readAscii(bytes, entry.pos, entry.size) });
  }
  const exifPointer = ifd0.get(0x8769);
  if (exifPointer) {
    const exifIfd = readIfd(bytes, tiff, readU(bytes, exifPointer.pos, 4, little), little);
    for (const [tag, label] of Object.entries(EXIF_TAGS)) {
      const entry = exifIfd.get(Number(tag));
      if (entry && entry.type === 2) values.push({ label, value: readAscii(bytes, entry.pos, entry.size) });
    }
  }
  const gpsPointer = ifd0.get(0x8825);
  if (gpsPointer) {
    const gps = readIfd(bytes, tiff, readU(bytes, gpsPointer.pos, 4, little), little);
    const latRef = gps.get(0x0001);
    const lonRef = gps.get(0x0003);
    const lat = gpsCoordinate(bytes, gps.get(0x0002), latRef ? readAscii(bytes, latRef.pos, 2) : "N", little);
    const lon = gpsCoordinate(bytes, gps.get(0x0004), lonRef ? readAscii(bytes, lonRef.pos, 2) : "E", little);
    if (lat !== null && lon !== null) {
      values.push({ label: "Posizione GPS", value: `${lat.toFixed(5)}, ${lon.toFixed(5)}` });
    }
  }
}

// Legge il commento JPEG (segmento COM) e la presenza di XMP
function readJpegSegments(bytes, values) {
  let pos = 2;
  while (pos + 4 <= bytes.length && bytes[pos] === 0xff) {
    const marker = bytes[pos + 1];
    if (marker === 0xda || marker === 0xd9) break;
    const length = (bytes[pos + 2] << 8) | bytes[pos + 3];
    const start = pos + 4;
    const end = Math.min(bytes.length, pos + 2 + length);
    if (marker === 0xe1) {
      if (readAscii(bytes, start, 4) === "Exif") readExif(bytes, start, end, values);
      else if (readAscii(bytes, start, 28).startsWith("http://ns.adobe.com/xap")) {
        values.push({ label: "XMP", value: "presente (contenuto non mostrato)" });
      }
    } else if (marker === 0xfe) {
      values.push({ label: "Commento", value: readAscii(bytes, start, end - start) });
    }
    pos = end;
  }
}

// Legge i testi di un PNG (tEXt e iTXt senza compressione)
function readPngText(bytes, values) {
  let pos = 8;
  while (pos + 12 <= bytes.length) {
    const length = ((bytes[pos] << 24) | (bytes[pos + 1] << 16) | (bytes[pos + 2] << 8) | bytes[pos + 3]) >>> 0;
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

// Restituisce i valori dei metadati leggibili (nome e valore) di un'immagine; lista vuota se non ce ne sono
export function readMetadataValues(bytes) {
  const values = [];
  const format = sniffFormat(bytes);
  if (format === "jpeg") readJpegSegments(bytes, values);
  if (format === "png") readPngText(bytes, values);
  return values;
}
