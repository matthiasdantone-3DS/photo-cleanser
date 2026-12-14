import { ACCEPTED_TYPES, LIMITS } from "./config.js";
import { EngineClient } from "./engine-client.js";
import { buildZip, uniqueName } from "./zip.js";

const STATE_LABELS = {
  queued: "In coda",
  processing: "In elaborazione",
  ok: "Oscurata",
  nessun_soggetto: "Nessun soggetto: non oscurata",
  da_rivedere: "Da rivedere",
  errore: "Errore",
};

const dom = {
  dropzone: document.getElementById("dropzone"),
  input: document.getElementById("file-input"),
  backgroundToggle: document.getElementById("background-toggle"),
  notice: document.getElementById("notice"),
  actions: document.getElementById("actions"),
  zipButton: document.getElementById("zip-button"),
  clearButton: document.getElementById("clear-button"),
  results: document.getElementById("results"),
  capabilities: document.getElementById("capabilities"),
  engineStatus: document.getElementById("engine-status"),
};

const items = [];
let engine = null;
let queueRunning = false;
let nextId = 1;

// Crea un elemento con classe e testo opzionali
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

// Opzioni di elaborazione scelte dall'utente
function currentOptions() {
  return { redactBackground: dom.backgroundToggle.checked };
}

// Mostra o nasconde l'avviso sui file scartati
function showNotice(messages) {
  if (!messages.length) {
    dom.notice.hidden = true;
    dom.notice.textContent = "";
    return;
  }
  dom.notice.textContent = `File non caricati: ${messages.join("; ")}.`;
  dom.notice.hidden = false;
}

// Disegna una funzione attiva o non attiva nella testata
function capabilityItem(label, on, hint) {
  const node = el("li", "", `${label}: ${on ? "attivo" : "non attivo"}`);
  node.dataset.on = on ? "true" : "false";
  if (hint) {
    node.title = hint;
  }
  return node;
}

// Aggiorna la testata con le fasi disponibili
function renderCapabilities(caps) {
  const reason = (phase) => {
    const found = caps.skipped.find((item) => item.phase === phase);
    return found ? found.reason : caps.segmenterError || "";
  };
  dom.capabilities.replaceChildren(
    capabilityItem("Volti", caps.faces, reason("volto")),
    capabilityItem("Soggetto e sfondo", caps.segmentation, caps.segmenterError || ""),
    capabilityItem("Loghi", caps.logos, reason("logo"))
  );
}

// Avvia il motore di Machine Learning in background mentre l'utente sceglie le foto
async function startEngine() {
  engine = new EngineClient((progress) => {
    dom.engineStatus.textContent = `${progress.message}…`;
  });
  try {
    const caps = await engine.start();
    renderCapabilities(caps);
    document.body.dataset.engine = "ready";
    dom.engineStatus.textContent = "Modelli pronti.";
    runQueue();
  } catch (error) {
    document.body.dataset.engine = "error";
    dom.engineStatus.textContent = `Impossibile preparare i modelli: ${error.message}. Ricarica la pagina o prova un altro browser.`;
    dom.capabilities.replaceChildren(el("li", "", "Modelli non disponibili"));
  }
}

// Costruisce la scheda di un file con anteprima dell'originale
function createItem(file) {
  const item = {
    id: nextId++,
    file,
    state: "queued",
    generation: 0,
    result: null,
    blob: null,
    resultUrl: null,
    originalUrl: URL.createObjectURL(file),
    manualBoxes: [],
    manualDirty: false,
    nodes: {},
  };
  const root = el("article", "item");
  const head = el("div", "item-head");
  const chip = el("span", "chip");
  head.append(el("h2", "item-name", file.name), chip);

  const original = el("figure", "pane");
  original.append(el("figcaption", "", "Originale"));
  const drawArea = el("div", "draw-area");
  const originalImage = el("img");
  originalImage.alt = `Originale: ${file.name}`;
  originalImage.src = item.originalUrl;
  const drawLayer = el("div", "draw-layer");
  drawArea.append(originalImage, drawLayer);
  original.append(drawArea);
  const manualBar = el("div", "manual-bar");
  const manualHint = el("p", "manual-hint", "Trascina sulla foto originale per coprire un logo. Puoi farlo anche su telefono.");
  const manualCount = el("span", "manual-count", "");
  const manualApply = el("button", "button button-quiet", "Applica i rettangoli");
  manualApply.type = "button";
  manualApply.disabled = true;
  manualApply.addEventListener("click", () => applyManual(item));
  const manualClear = el("button", "button button-quiet", "Togli tutti i rettangoli");
  manualClear.type = "button";
  manualClear.addEventListener("click", () => clearManual(item));
  manualBar.append(manualHint, manualCount, manualApply, manualClear);

  const redacted = el("figure", "pane");
  redacted.append(el("figcaption", "", "Oscurata"));
  const resultBody = el("div", "pane-body");
  redacted.append(resultBody);

  const panes = el("div", "panes");
  panes.append(original, redacted);

  const note = el("p", "item-note");
  const soft = el("p", "item-note-soft");
  const issues = el("ul", "item-issues");

  const metaGrid = el("div", "meta-grid");
  const metaOriginalList = el("ul", "meta-list");
  const metaOutputList = el("ul", "meta-list");
  const metaOriginal = el("section", "meta-box");
  metaOriginal.append(el("h3", "meta-title", "Metadati originale"), metaOriginalList);
  const metaOutput = el("section", "meta-box");
  metaOutput.append(el("h3", "meta-title", "Metadati oscurata"), metaOutputList);
  metaGrid.append(metaOriginal, metaOutput);

  const download = el("button", "button", "Scarica PNG");
  download.type = "button";
  download.disabled = true;
  download.addEventListener("click", () => downloadItem(item));
  const retry = el("button", "button button-quiet", "Riprova");
  retry.type = "button";
  retry.hidden = true;
  retry.addEventListener("click", () => retryItem(item));
  const remove = el("button", "button button-quiet", "Rimuovi");
  remove.type = "button";
  remove.addEventListener("click", () => removeItem(item));
  const actions = el("div", "item-actions");
  actions.append(download, retry, remove);

  root.append(head, panes, manualBar, note, soft, issues, metaGrid, actions);
  item.nodes = { root, chip, resultBody, note, soft, issues, download, retry, metaOriginalList, metaOutputList, drawArea, drawLayer, manualCount, manualApply, manualClear };
  attachDrawing(item);
  return item;
}

// Riassume in una frase cosa è stato fatto sul file
function describeResult(item) {
  const result = item.result;
  if (!result) {
    return "";
  }
  const parts = [];
  if (item.state === "nessun_soggetto") {
    parts.push("Non è stato trovato nessun soggetto principale, quindi nulla è stato oscurato.");
  } else if (item.state !== "errore") {
    const counts = [];
    const faces = result.detections.volto || 0;
    const logos = result.detections.logo || 0;
    if (faces) {
      counts.push(`${faces} ${faces === 1 ? "volto" : "volti"}`);
    }
    const manual = result.detections.manuale || 0;
    if (manual) {
      counts.push(`${manual} ${manual === 1 ? "area scelta a mano" : "aree scelte a mano"}`);
    }
    if (logos) {
      counts.push(`${logos} ${logos === 1 ? "logo" : "loghi"}`);
    }
    const background = result.backgroundRedactedPx > 0 ? " Sfondo oscurato." : " Sfondo intatto.";
    parts.push(counts.length ? `Oscurati: ${counts.join(" e ")}.${background}` : background.trim());
  }
  if (item.blob) {
    const removed = result.metadataRemoved || [];
    parts.push(removed.length ? `Metadati rimossi: ${removed.join(", ")}.` : "Nessun metadato da rimuovere.");
  }
  return parts.join(" ");
}

// Aggiorna il contatore e i pulsanti dei rettangoli della scheda
function renderManual(item) {
  const { manualCount, manualApply, manualClear } = item.nodes;
  const n = item.manualBoxes.length;
  manualCount.textContent = n ? `${n} ${n === 1 ? "rettangolo" : "rettangoli"}` : "Nessun rettangolo";
  manualApply.disabled = !item.manualDirty;
  manualClear.disabled = n === 0;
  Array.from(item.nodes.drawLayer.querySelectorAll(".manual-box")).forEach((node) => node.remove());
  item.manualBoxes.forEach((box, index) => {
    const node = el("div", "manual-box");
    node.style.left = `${Math.min(box[0], box[2]) * 100}%`;
    node.style.top = `${Math.min(box[1], box[3]) * 100}%`;
    node.style.width = `${Math.abs(box[2] - box[0]) * 100}%`;
    node.style.height = `${Math.abs(box[3] - box[1]) * 100}%`;
    const remove = el("button", "manual-remove", "×");
    remove.type = "button";
    remove.setAttribute("aria-label", "Togli questo rettangolo");
    remove.addEventListener("click", (event) => {
      event.stopPropagation();
      item.manualBoxes.splice(index, 1);
      item.manualDirty = true;
      renderManual(item);
    });
    node.append(remove);
    item.nodes.drawLayer.append(node);
  });
}

// Collega il disegno dei rettangoli (mouse, penna e dito) all'area della foto originale
function attachDrawing(item) {
  const { drawArea, drawLayer } = item.nodes;
  let start = null;
  let preview = null;
  const pointAt = (event) => {
    const rect = drawArea.getBoundingClientRect();
    return [
      Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
      Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height)),
    ];
  };
  drawLayer.addEventListener("pointerdown", (event) => {
    if (event.target.closest(".manual-remove")) return;
    event.preventDefault();
    start = pointAt(event);
    drawLayer.setPointerCapture(event.pointerId);
    preview = el("div", "manual-box manual-box-preview");
    drawLayer.append(preview);
  });
  drawLayer.addEventListener("pointermove", (event) => {
    if (!start || !preview) return;
    const [x, y] = pointAt(event);
    preview.style.left = `${Math.min(start[0], x) * 100}%`;
    preview.style.top = `${Math.min(start[1], y) * 100}%`;
    preview.style.width = `${Math.abs(x - start[0]) * 100}%`;
    preview.style.height = `${Math.abs(y - start[1]) * 100}%`;
  });
  const finish = (event) => {
    if (!start) return;
    const [x, y] = pointAt(event);
    const box = [Math.min(start[0], x), Math.min(start[1], y), Math.max(start[0], x), Math.max(start[1], y)];
    start = null;
    if (preview) preview.remove();
    preview = null;
    if (box[2] - box[0] > 0.01 && box[3] - box[1] > 0.01) {
      item.manualBoxes.push(box.map((v) => Math.round(v * 10000) / 10000));
      item.manualDirty = true;
      renderManual(item);
    }
  };
  drawLayer.addEventListener("pointerup", finish);
  drawLayer.addEventListener("pointercancel", () => {
    start = null;
    if (preview) preview.remove();
    preview = null;
  });
}

// Applica i rettangoli: la scheda torna in coda e viene rielaborata con le aree scelte
function applyManual(item) {
  item.manualDirty = false;
  resetForReprocess(item);
  runQueue();
  renderManual(item);
}

// Toglie tutti i rettangoli della scheda; il risultato resta fino alla prossima elaborazione
function clearManual(item) {
  item.manualBoxes = [];
  item.manualDirty = true;
  renderManual(item);
}

// Riempie una lista di metadati con etichetta e valore, oppure mostra un messaggio se è vuota
function fillMetaList(list, values, emptyText) {
  if (!values || !values.length) {
    list.replaceChildren(el("li", "meta-empty", emptyText));
    return;
  }
  list.replaceChildren(...values.map((entry) => {
    const row = el("li", "meta-row");
    row.append(el("span", "meta-key", entry.label), el("span", "meta-value", entry.value));
    return row;
  }));
}

// Mostra i metadati letti nell'originale e quelli rimasti nel risultato
function renderMeta(item) {
  const { metaOriginalList, metaOutputList } = item.nodes;
  const result = item.result;
  if (!result) {
    fillMetaList(metaOriginalList, [], "In attesa dell'elaborazione");
    fillMetaList(metaOutputList, [], "In attesa dell'elaborazione");
    return;
  }
  fillMetaList(metaOriginalList, result.metadataOriginal, "Nessun metadato leggibile");
  if (item.blob) {
    fillMetaList(metaOutputList, result.metadataOutput, "Nessun metadato: il file scaricato è pulito");
  } else {
    fillMetaList(metaOutputList, [], "Nessuna immagine prodotta");
  }
}

// Aggiorna la scheda in base allo stato del file
function renderItem(item) {
  const { chip, resultBody, note, soft, issues, download, retry, root } = item.nodes;
  chip.textContent = STATE_LABELS[item.state] || item.state;
  chip.dataset.state = item.state;
  root.dataset.state = item.state;
  if (item.result) {
    root.dataset.result = JSON.stringify(item.result);
  } else {
    delete root.dataset.result;
  }
  resultBody.replaceChildren();
  if (item.resultUrl) {
    const image = el("img");
    image.alt = `Oscurata: ${item.file.name}`;
    image.src = item.resultUrl;
    resultBody.append(image);
  } else if (item.state === "processing") {
    const waiting = el("p", "placeholder");
    waiting.append(el("span", "spinner"), document.createTextNode("Elaborazione in corso"));
    resultBody.append(waiting);
  } else if (item.state === "queued") {
    const text = document.body.dataset.engine === "loading" ? "In attesa dei modelli" : "In attesa";
    resultBody.append(el("p", "placeholder", text));
  } else {
    resultBody.append(el("p", "placeholder", "Nessuna immagine prodotta"));
  }
  note.textContent = describeResult(item);
  const result = item.result;
  soft.textContent = result && result.downscaled
    ? `Per i limiti del browser l'immagine è stata ridotta da ${result.originalWidth}x${result.originalHeight} a ${result.width}x${result.height} pixel.`
    : "";
  const messages = result && result.errors ? result.errors : [];
  issues.replaceChildren(...messages.map((message) => el("li", "", message)));
  download.disabled = !item.blob;
  retry.hidden = item.state !== "errore";
  renderMeta(item);
  renderManual(item);
}

// Elabora un file nel motore e salva il risultato nella scheda, scartandolo se nel frattempo è stato rielaborato
async function processItem(item) {
  const generation = item.generation;
  item.state = "processing";
  renderItem(item);
  try {
    const { result, blob } = await engine.process(item.file, { ...currentOptions(), manualBoxes: item.manualBoxes.slice() });
    if (!items.includes(item) || item.generation !== generation) {
      return;
    }
    if (blob) {
      item.blob = blob;
      item.resultUrl = URL.createObjectURL(blob);
    }
    item.result = result;
    item.state = result.status;
  } catch (error) {
    if (!items.includes(item) || item.generation !== generation) {
      return;
    }
    item.result = { status: "errore", detections: {}, metadataRemoved: [], errors: [error.message || "Elaborazione non riuscita."] };
    item.state = "errore";
  }
  renderItem(item);
}

// Elabora le immagini una alla volta, appena i modelli sono pronti
async function runQueue() {
  if (queueRunning || !engine || document.body.dataset.engine !== "ready") {
    return;
  }
  queueRunning = true;
  try {
    let next = items.find((item) => item.state === "queued");
    while (next) {
      await processItem(next);
      updateActions();
      next = items.find((item) => item.state === "queued");
    }
  } finally {
    queueRunning = false;
    updateActions();
  }
}

// Riporta una scheda allo stato di attesa, scartando il risultato precedente
function resetForReprocess(item) {
  item.generation += 1;
  item.state = "queued";
  item.result = null;
  item.blob = null;
  if (item.resultUrl) {
    URL.revokeObjectURL(item.resultUrl);
    item.resultUrl = null;
  }
  renderItem(item);
}

// Mostra o nasconde i pulsanti globali in base all'elenco
function updateActions() {
  dom.actions.hidden = items.length === 0;
  dom.zipButton.disabled = items.filter((item) => item.blob).length < 1;
}

// Aggiunge i file scelti, scartando quelli non adatti
function addFiles(fileList) {
  const accepted = [];
  const skipped = [];
  for (const file of Array.from(fileList)) {
    if (!ACCEPTED_TYPES.includes(file.type)) {
      skipped.push(`${file.name} (formato non supportato)`);
    } else if (file.size > LIMITS.maxFileBytes) {
      skipped.push(`${file.name} (supera ${Math.round(LIMITS.maxFileBytes / 1048576)} MB)`);
    } else {
      accepted.push(file);
    }
  }
  const room = Math.max(0, LIMITS.maxFiles - items.length);
  if (accepted.length > room) {
    skipped.push(`${accepted.length - room} oltre il limite di ${LIMITS.maxFiles} immagini`);
    accepted.length = room;
  }
  for (const file of accepted) {
    const item = createItem(file);
    items.push(item);
    dom.results.append(item.nodes.root);
    renderItem(item);
  }
  showNotice(skipped);
  updateActions();
  runQueue();
}

// Salva un Blob come file scaricato
function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Nome del file di output: <originale>_redacted.png
function outputName(item) {
  const dot = item.file.name.lastIndexOf(".");
  const stem = dot > 0 ? item.file.name.slice(0, dot) : item.file.name;
  return `${stem || "immagine"}_redacted.png`;
}

// Scarica il PNG oscurato di una scheda
function downloadItem(item) {
  if (item.blob) {
    saveBlob(item.blob, outputName(item));
  }
}

// Rimette in coda un file andato in errore
function retryItem(item) {
  resetForReprocess(item);
  runQueue();
}

// Toglie una scheda dall'elenco e libera la memoria
function removeItem(item) {
  const index = items.indexOf(item);
  if (index === -1) {
    return;
  }
  items.splice(index, 1);
  URL.revokeObjectURL(item.originalUrl);
  if (item.resultUrl) {
    URL.revokeObjectURL(item.resultUrl);
  }
  item.blob = null;
  item.nodes.root.remove();
  updateActions();
}

// Svuota tutto l'elenco
function clearAll() {
  for (const item of [...items]) {
    removeItem(item);
  }
  showNotice([]);
}

// Scarica tutte le immagini oscurate in un unico ZIP, con un report JSON
async function downloadZip() {
  dom.zipButton.disabled = true;
  try {
    const used = new Set(["report.json"]);
    const entries = [];
    const report = [];
    for (const item of items) {
      if (!item.result) {
        continue;
      }
      let name = null;
      if (item.blob) {
        name = uniqueName(outputName(item), used);
        entries.push({ name, data: new Uint8Array(await item.blob.arrayBuffer()) });
      }
      const { detectionDetails, ...summary } = item.result;
      report.push({ ...summary, input: item.file.name, output: name, detectionDetails });
    }
    entries.push({ name: "report.json", data: new TextEncoder().encode(JSON.stringify({ files: report }, null, 2)) });
    saveBlob(buildZip(entries), "redactor.zip");
  } finally {
    updateActions();
  }
}

["dragenter", "dragover"].forEach((type) => {
  dom.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dom.dropzone.dataset.active = "true";
  });
});

["dragleave", "drop"].forEach((type) => {
  dom.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dom.dropzone.dataset.active = "false";
  });
});

dom.dropzone.addEventListener("drop", (event) => {
  if (event.dataTransfer && event.dataTransfer.files.length) {
    addFiles(event.dataTransfer.files);
  }
});

// Evita che il browser apra un file lasciato cadere fuori dalla zona di caricamento
["dragover", "drop"].forEach((type) => {
  window.addEventListener(type, (event) => event.preventDefault());
});

dom.input.addEventListener("change", () => {
  addFiles(dom.input.files);
  dom.input.value = "";
});

// Cambiando l'opzione sfondo, le foto già caricate vengono rielaborate
dom.backgroundToggle.addEventListener("change", () => {
  for (const item of items) {
    resetForReprocess(item);
  }
  updateActions();
  runQueue();
});

dom.zipButton.addEventListener("click", downloadZip);
dom.clearButton.addEventListener("click", clearAll);

startEngine();
