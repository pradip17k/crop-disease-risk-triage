export const labels = ['healthy', 'early_blight', 'late_blight', 'septoria'];
const diseases = new Set(labels.filter(label => label !== 'healthy'));
const maxBytes = 5 * 1024 * 1024;

export class AnalysisInterrupted extends Error {}

function imageType(bytes) {
  const starts = (...signature) => signature.every((value, index) => bytes[index] === value);
  if (starts(255, 216, 255)) return 'image/jpeg';
  if (starts(137, 80, 78, 71, 13, 10, 26, 10)) return 'image/png';
  if (starts(82, 73, 70, 70) && String.fromCharCode(...bytes.slice(8, 12)) === 'WEBP') return 'image/webp';
  return '';
}

export class PhotoBatch {
  constructor(limit = 25, inspectPreview = null) {
    this.inspectPreview = inspectPreview;
    this.limit = limit;
    this.items = [];
    this.skippedDigests = new Set();
    this.nextId = 1;
  }

  get overLimit() {
    return this.skippedDigests.size;
  }

  get occupiedSlots() {
    return this.items.filter(item => item.file && item.state !== 'failed').length;
  }

  get remaining() {
    return this.items.filter(item => item.state === 'pending' || item.state === 'interrupted');
  }

  async add(file, reference = null) {
    const item = {
      id: this.nextId++, name: file.name, state: 'pending',
      duplicateCount: 0, reference, digest: '', error: '', result: null
    };
    try {
      if (file.size > maxBytes) throw Error('File exceeds 5 MB. Choose a smaller photo.');
      const buffer = await file.arrayBuffer();
      const hash = await crypto.subtle.digest('SHA-256', buffer);
      item.digest = Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, '0')).join('');
      const existing = this.items.find(entry => entry.digest === item.digest);
      if (existing) {
        existing.duplicateCount += 1;
        if (reference) existing.reference = reference;
        return existing;
      }
      const type = imageType(new Uint8Array(buffer));
      if (!type) throw Error('Unsupported or damaged file. Choose a JPG, PNG or WebP photo.');
      // Use the identified format even if the camera omits its MIME type.
      const photo = file.type === type ? file : new Blob([file], {type});
      if (this.occupiedSlots >= this.limit) {
        this.skippedDigests.add(item.digest);
        return;
      }
      this.skippedDigests.delete(item.digest);
      item.url = URL.createObjectURL(photo);
      if (this.inspectPreview) await this.inspectPreview(item.url);
      item.file = photo;
    } catch (error) {
      if (item.url) {
        URL.revokeObjectURL(item.url);
        item.url = '';
      }
      item.state = 'failed';
      item.error = error.message || 'Unable to read this file. Choose another photo.';
    }
    this.items.push(item);
    return item;
  }

  remove(id) {
    const index = this.items.findIndex(item => item.id === id);
    if (index < 0) return;
    const [item] = this.items.splice(index, 1);
    if (item.url) URL.revokeObjectURL(item.url);
  }

  clear() {
    for (const item of this.items) if (item.url) URL.revokeObjectURL(item.url);
    this.items = [];
    this.skippedDigests.clear();
  }

  async analyze(send, progress, selectedId) {
    const pending = this.remaining.filter(item => selectedId === undefined || item.id === selectedId);
    for (const [index, item] of pending.entries()) {
      item.state = 'analyzing';
      item.error = '';
      progress(index, pending.length, item);
      try {
        item.result = await send(item.file);
        item.state = 'done';
      } catch (error) {
        if (error instanceof AnalysisInterrupted) {
          item.state = 'interrupted';
          item.error = error.message;
          return item;
        }
        item.state = 'failed';
        item.error = error.message || 'Analysis failed. Try this photo again.';
      }
    }
    progress(pending.length, pending.length, null);
  }
}

export function summarize(items) {
  const counts = Object.fromEntries([...labels, 'unsure'].map(label => [label, 0]));
  const totals = {counts, retakes: 0, experts: 0, failures: 0, duplicates: 0, suspected: false, pending: 0};
  for (const item of items) {
    totals.duplicates += item.duplicateCount;
    if (item.state === 'failed' || item.state === 'interrupted') totals.failures++;
    if (item.state === 'pending' || item.state === 'analyzing') totals.pending++;
    const r = item.result;
    if (!r) continue;
    if (r.mode === 'model') {
      counts[r.prediction ?? r.label]++;
      if (diseases.has(r.label) || diseases.has(r.mirror_label) || diseases.has(r.rotated_label) || r.candidates?.some(label => diseases.has(label))) totals.suspected = true;
    }
    if (r.decision.action === 'recapture') totals.retakes++;
    if (r.decision.action === 'expert') totals.experts++;
  }
  return totals;
}

function csvCell(value) {
  let text = String(value ?? '');
  // Quoting preserves delimiters. Prefix spreadsheet formula-like text separately.
  if (/^\s*[=+@-]|^[\t\r\n]/u.test(text)) text = "'" + text;
  return '"' + text.replaceAll('"', '""') + '"';
}

export function batchCsv(batch, group) {
  const summary = summarize(batch.items);
  const rows = [['group', 'suspected_disease_flag', 'files_over_limit', 'file', 'sha256', 'copies_skipped',
    'status', 'prediction', 'top_model_label', 'model_score', 'provisional_threshold',
    'next_step', 'reason', 'dataset_reference', 'model', 'plausible_labels', 'training_reference', 'mirror_label', 'rotated_label',
    'historical_field_cohort_size', 'historical_field_predicted_as_top_label', 'historical_field_matched_top_label',
    'historical_field_healthy_among_top_label', 'historical_field_reference_total_for_top_label']];
  for (const item of batch.items) {
    const r = item.result;
    rows.push([group, summary.suspected, batch.overLimit, item.name, item.digest, item.duplicateCount,
      r?.mode ?? item.state, r?.prediction ?? r?.label, r?.label, r?.confidence, r?.score_threshold,
      r?.decision.action, item.error || r?.decision.reason, item.reference?.label, r?.model,
      r?.candidates?.join('|'), item.reference?.training, r?.mirror_label, r?.rotated_label,
      r?.historical_field?.cohort_size, r?.historical_field?.predicted, r?.historical_field?.matched,
      r?.historical_field?.healthy_reference, r?.historical_field?.reference_total]);
  }
  return rows.map(row => row.map(csvCell).join(',')).join('\r\n') + '\r\n';
}
