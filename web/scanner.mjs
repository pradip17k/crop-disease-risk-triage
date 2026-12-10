import { AnalysisInterrupted, PhotoBatch, batchCsv, labels, summarize } from './batch.mjs';

import {fieldReferences} from './field-references.mjs';

const names = {
  healthy: 'Healthy', early_blight: 'Early blight', late_blight: 'Late blight',
  septoria: 'Septoria leaf spot', unsure: 'Unsure'
};
const actions = {recapture: 'Retake photo', expert: 'Request expert review', guidance: 'Read basic guidance'};
const controlled = Object.entries({healthy:'healthy', early_blight:'early', late_blight:'late', septoria:'septoria'})
  .flatMap(([label, base]) => [1, 2].map(number => {
    const key = number === 1 ? base : base + number;
    const training = number === 2 || label === 'late_blight';
    return {key, label, training, name: names[label] + ' ' + number,
      path: 'samples/' + (training ? 'training/' : '') + key + '.jpg'};
  }));
const samples = [...fieldReferences, ...controlled];

let activeReference = fieldReferences[0];
let magnified = false;
let activeBatchId = null;
let compare = false;
let comparisonReference = fieldReferences[0];

function updateFeature() {
  const previews = batch.items.filter(entry => entry.url);
  if (activeBatchId !== null && !previews.some(entry => entry.id === activeBatchId)) {
    activeBatchId = previews[0]?.id ?? null;
    magnified = false;
  }
  const selected = previews.find(entry => entry.id === activeBatchId);
  const sample = activeReference;
  const item = selected ?? batch.items.find(entry => entry.reference?.key === sample.key);
  const result = item?.result;
  const photo = $('#feature-photo');
  const path = selected?.url ?? sample.path;
  if (photo.getAttribute('src') !== path) photo.src = path;
  photo.alt = selected ? 'Selected batch photo: ' + selected.name : 'PlantDoc reference labelled ' + names[sample.label];
  photo.classList.toggle('magnified', magnified);
  $('#zoom').setAttribute('aria-pressed', String(magnified));
  $('#zoom').textContent = magnified ? 'Fit photo' : 'Enlarge';
  $('#feature-label').textContent = selected ? selected.name : sample.name;
  $('#feature-origin').textContent = selected ? (selected.reference ? (selected.reference.training ? 'Training reference · ' : 'Batch reference · ') + names[selected.reference.label] : 'Uploaded photo') : 'PlantDoc reference label';
  $('#source-refs').setAttribute('aria-pressed', String(!selected));
  $('#source-batch').setAttribute('aria-pressed', String(Boolean(selected)));
  $('#source-batch').disabled = !previews.length;
  $('#source-batch').textContent = 'Batch (' + previews.length + ')';
  $('#class-filter').hidden = Boolean(selected);
  $('#bench-thumbs').hidden = Boolean(selected);
  $('#batch-thumbs').hidden = !selected;
  const batchThumbs = previews.map(entry => `<button data-batch-id="${entry.id}" aria-pressed="${entry.id === activeBatchId}">
    <img alt="" src="${entry.url}"><span>${esc(entry.name)}<small>${esc(entry.result ? actions[entry.result.decision.action] : entry.state)}</small></span></button>`).join('');
  if ($('#batch-thumbs').dataset.markup !== batchThumbs) {
    const focused = document.activeElement?.dataset.batchId;
    $('#batch-thumbs').innerHTML = batchThumbs;
    $('#batch-thumbs').dataset.markup = batchThumbs;
    if (focused) document.querySelector(`[data-batch-id="${Number(focused)}"]`)?.focus({preventScroll:true});
  }
  $('#compare').hidden = !selected;
  const comparing = Boolean(selected && compare);
  $('#compare').setAttribute('aria-pressed', String(comparing));
  $('#compare').textContent = comparing ? 'Close comparison' : 'Compare reference';
  $('#compare-pane').hidden = !comparing;
  $('.bench-frame').classList.toggle('side-by-side', comparing);
  if (comparing) {
    $('#compare-photo').src = comparisonReference.path;
    $('#compare-photo').alt = 'PlantDoc reference labelled ' + names[comparisonReference.label];
    $('#compare-select').value = comparisonReference.key;
  }
  for (const button of document.querySelectorAll('[data-inspect]')) {
    button.setAttribute('aria-pressed', String(!selected && button.dataset.inspect === sample.key));
  }
  const add = $('#feature-add');
  add.disabled = busy || !limitsReady || Boolean(result) || item?.state === 'failed' ||
    (!item && batch.occupiedSlots >= batch.limit) || batch.occupiedSlots > batch.limit;
  add.textContent = busy ? 'Working…' : result ? 'Analysis complete' : !item && batch.occupiedSlots >= batch.limit ?
    'Batch is full' : item?.state === 'interrupted' ? 'Retry selected photo' : 'Analyze selected photo';
  const dual = $('#dual-run');
  dual.hidden = result?.mode !== 'model' || Boolean(item?.dinoLabel);
  dual.disabled = Boolean(item?.dinoPending);
  dual.textContent = item?.dinoPending ? 'Running DINOv2…' : 'Compare with DINOv2';
  $('#dual-result').textContent = item?.dinoLabel
    ? `Original photo · MobileNet: ${names[result.label]} · Experimental DINOv2: ${names[item.dinoLabel]}. ${result.label === item.dinoLabel ? 'Both top labels agree.' : 'The top labels differ.'}`
    : item?.dinoError || '';
  const status = result?.mode === 'model' ? names[result.prediction ?? result.label] :
    result?.mode === 'quality' ? 'Retake photo' : item?.state === 'failed' ? 'Photo skipped' : item?.error ? 'Scan interrupted' :
    item?.state === 'analyzing' ? 'Analyzing…' : 'Ready to scan';
  $('#specimen-result').innerHTML = `<h3>${esc(status)}</h3>` + (result ?
    `${result.mode === 'model' ? scoreBars(result) : ''}<p><strong>${esc(actions[result.decision.action])}.</strong> ${esc(result.decision.reason)}</p>${fieldContext(result)}` :
    `<p>${esc(item?.error || (connected ? 'Run the local model on the selected photo to see its scores and recommended next step.' : 'Connect the local model to analyze the selected photo.'))}</p>`);
}

function referenceCards(selection) {
  return selection.map(sample => `<button type="button" class="sample-card" data-sample="${sample.key}">
    <img loading="lazy" src="${sample.path}" alt="" width="256" height="256"><span>${esc(sample.name)}</span>${sample.training ? '<small>Training photo</small>' : ''}</button>`).join('');
}

async function inspectPreview(url) {
  const probe = new Image();
  probe.src = url;
  try {
    await probe.decode();
  } catch {
    throw Error('Unable to open this photo. Choose an undamaged JPG, PNG or WebP.');
  }
  if (probe.naturalWidth * probe.naturalHeight > 20000000) {
    throw Error('Photo exceeds 20 megapixels. Export a smaller copy.');
  }
}

const batch = new PhotoBatch(25, inspectPreview);
const $ = selector => document.querySelector(selector);
const esc = value => String(value ?? '').replace(/[&<>"']/g, char => (
  {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[char]
));
const percent = value => `${(value * 100).toFixed(1)}%`;
let connected = false;
let limitsReady = false;
let group = 'Same plant';
let busy = false;
let activity = '';
let completed = 0;
let total = 0;

function setStatus(status) {
  connected = status?.model_connected === true;
  limitsReady = Boolean(status);
  if (Number.isInteger(status?.max_batch_files) && status.max_batch_files > 0) {
    batch.limit = status.max_batch_files;
  }
}

export function mountScanner(status, refreshStatus) {
  setStatus(status);
  $('#app').innerHTML = `
    <section class="bench" aria-labelledby="scanner-title">
      <div class="bench-heading"><h1 id="scanner-title">Leaf workbench</h1>
        <span class="status"><span class="dot"></span><span id="model-status"></span></span>
        <button class="btn" id="hero-upload">↑ Upload photos</button></div>
      <div class="bench-grid">
        <section class="bench-library"><h2>Photo library</h2>
          <div class="library-sources" role="group" aria-label="Photo source"><button id="source-refs">References</button><button id="source-batch">Batch</button></div>
          <select id="class-filter" aria-label="Filter specimens by reference label"><option value="">All reference labels</option>
            ${labels.map(label => `<option value="${label}">${names[label]}</option>`).join('')}</select>
          <div id="batch-thumbs" hidden></div><div id="bench-thumbs">${fieldReferences.map(sample => `<button data-inspect="${sample.key}" data-label="${sample.label}">
            <img alt="" loading="lazy" src="${sample.path}"><span>${esc(names[sample.label])}<small>${esc(sample.name.split(' · ')[1])}</small></span></button>`).join('')}</div>
        </section>
        <figure class="bench-view"><div class="bench-viewbar"><span>Photo viewer</span><button id="compare" hidden>Compare reference</button><button id="zoom" aria-pressed="false">Enlarge</button></div>
          <div class="bench-frame"><div class="primary-photo"><img id="feature-photo" alt=""></div>
            <div id="compare-pane" hidden><label for="compare-select">PlantDoc reference</label><select id="compare-select">${fieldReferences.map(entry => `<option value="${entry.key}">${esc(entry.name)}</option>`).join('')}</select>
              <div><img id="compare-photo" alt=""></div></div></div>
          <figcaption><small id="feature-origin">PlantDoc reference label</small><strong id="feature-label"></strong></figcaption>
        </figure>
        <section class="bench-inspector"><h2>Model readout</h2><div id="specimen-result" aria-live="polite"></div>
          <button id="feature-add"></button><button class="btn" id="dual-run" hidden>Compare with DINOv2</button><p id="dual-result" aria-live="polite"></p>
          <p class="bench-limit">Healthy field leaves can receive high disease scores. <a href="#evidence">Compare field results ↗</a></p>
        </section>
      </div>
    </section>
    <div class="scan-layout">
      <section class="panel body" aria-labelledby="upload-heading">
        <h2 id="upload-heading">Add leaf photos</h2>
        <label class="group-label" for="group">These photos come from</label>
        <select id="group"><option>Same plant</option><option>Same tomato crop</option></select>
        <div id="drop" class="upload batch-drop">
          <i class="upload-arrow" aria-hidden="true">↑</i><strong>Drop your leaf photos here</strong>
          <p>JPG, PNG or WebP · Up to 5 MiB per file · <span id="batch-limit"></span> per batch</p>
          <div class="button-row"><button class="btn" id="choose">Choose photos</button><button class="btn" id="camera">Take a photo</button></div>
        </div>
        <input id="file" type="file" accept="image/jpeg,image/png,image/webp" multiple hidden>
        <input id="camera-file" type="file" accept="image/*" capture="environment" hidden>
        <p class="photo-tips">Fill the frame with one leaf, tap to focus, and use even daylight.</p>
        <p class="photo-tips">Scoring saves a local file fingerprint. Keep evaluation photos in <a href="#collection">Field collection</a> with predictions hidden.</p>
        <details class="demo" id="field-library"><summary>Try 25 field reference photos</summary>
          <p class="photo-tips">Select individual leaves or load the field set. Labels come from the archived PlantDoc benchmark.</p>
          <button class="btn" id="field-references"></button>
          <div class="sample-grid">${referenceCards(fieldReferences)}</div>
          <p class="sample-credit">PlantDoc · <a href="samples/credits.json">Photo credits &amp; CC BY 4.0</a></p>
        </details>
        <details class="demo"><summary>Try 8 controlled reference photos</summary>
          <p class="photo-tips">Five of these PlantVillage photos were used for training.</p>
          <button class="btn" id="all-references"></button>
          <div class="sample-grid">${referenceCards(controlled)}</div>
          <p class="sample-credit">PlantVillage · <a href="samples/credits.json">Photo credits &amp; CC BY-SA 3.0</a></p>
        </details>
        <button class="btn primary full" id="analyze">Analyze photos</button>
        <p class="live-progress" role="status" id="activity" tabindex="-1"></p><progress id="progress" aria-label="Batch progress" hidden></progress>
        <button class="results-link" id="show-results" hidden>View photo results ↓</button>
      </section>
      <section class="panel body batch-summary" aria-labelledby="summary-heading">
        <h2 id="summary-heading">Batch overview</h2>
        <div id="summary"></div>
        <div class="button-row"><button class="btn" id="csv">Download CSV</button><button class="btn" id="clear">Clear batch</button></div>
        <aside class="scope-note"><h3>Screening limits</h3><p>The model covers four tomato leaf labels. Healthy field leaves can receive high disease scores. Other crops and diseases can receive misleading scores.</p><a href="#evidence">See field results →</a> · <a href="#pairs">Compare backgrounds →</a></aside>
      </section>
    </div>
    <section class="panel body list-panel" aria-labelledby="photos-heading">
      <h2 id="photos-heading" tabindex="-1">Photos <span id="photo-count"></span></h2>
      <div id="photo-list"></div>
    </section>`;
  $('#hero-upload').onclick = () => $('#file').click();
  $('#source-refs').onclick = () => { activeBatchId = null; magnified = false; updateFeature(); };
  $('#source-batch').onclick = () => { activeBatchId = batch.items.find(entry => entry.url)?.id ?? null; magnified = false; updateFeature(); };
  $('#batch-thumbs').onclick = event => {
    const button = event.target.closest('[data-batch-id]');
    if (button) { activeBatchId = Number(button.dataset.batchId); magnified = false; updateFeature(); }
  };
  $('#compare').onclick = () => { compare = !compare; updateFeature(); };
  $('#compare-select').onchange = event => {
    comparisonReference = fieldReferences.find(entry => entry.key === event.target.value);
    updateFeature();
  };
  $('#class-filter').value = '';
  $('#class-filter').onchange = event => {
    const label = event.target.value;
    for (const button of document.querySelectorAll('[data-inspect]')) {
      button.hidden = Boolean(label) && button.dataset.label !== label;
    }
    if (label && activeReference.label !== label) {
      activeReference = fieldReferences.find(sample => sample.label === label);
      magnified = false;
    }
    updateFeature();
  };
  $('#bench-thumbs').onclick = event => {
    const button = event.target.closest('[data-inspect]');
    if (!button) return;
    activeReference = fieldReferences.find(sample => sample.key === button.dataset.inspect);
    magnified = false;
    updateFeature();
  };
  $('#zoom').onclick = () => { magnified = !magnified; updateFeature(); };
  $('#dual-run').onclick = async () => {
    const item = activeBatchId === null ? batch.items.find(entry => entry.reference?.key === activeReference.key) : batch.items.find(entry => entry.id === activeBatchId);
    if (!item?.file || item.dinoPending) return;
    item.dinoPending = true;
    item.dinoError = '';
    updateFeature();
    try {
      const response = await fetch('/api/compare-models', {method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({image:await imageData(item.file)}), signal:AbortSignal.timeout(90000)});
      const data = await response.json();
      if (!response.ok || !labels.includes(data.dinov2_label) || data.label !== item.result.label) throw Error(data.error || 'Could not compare these predictions.');
      item.dinoLabel = data.dinov2_label;
    } catch (error) {
      item.dinoError = error.message;
    } finally {
      item.dinoPending = false;
      if ($('#dual-run')) updateFeature();
    }
  };
  $('#feature-add').onclick = async () => {
    const sample = activeReference;
    let item = activeBatchId === null ? batch.items.find(entry => entry.reference?.key === sample.key) : batch.items.find(entry => entry.id === activeBatchId);
    if (!item) {
      await addReferences([sample]);
      item = batch.items.find(entry => entry.reference?.key === sample.key);
    }
    if (item) await analyze(refreshStatus, item.id);
    else if ($('#specimen-result')) $('#specimen-result').textContent = activity || 'Could not add this reference. Check your batch below.';
  };
  $('#group').value = group;
  $('#group').onchange = event => { group = event.target.value; render(); };
  $('#show-results').onclick = () => {
    $('#photos-heading').focus();
    $('#photos-heading').scrollIntoView({block: 'start'});
  };
  $('#choose').onclick = () => $('#file').click();
  $('#camera').onclick = () => $('#camera-file').click();
  for (const input of [$('#file'), $('#camera-file')]) {
    input.onchange = async () => {
      const files = Array.from(input.files);
      input.value = '';
      if (!files.length) return;
      await addFiles(files);
    };
  }
  const drop = $('#drop');
  drop.ondragover = event => { event.preventDefault(); if (!busy) drop.classList.add('drag'); };
  drop.ondragleave = () => drop.classList.remove('drag');
  drop.ondrop = event => {
    event.preventDefault();
    drop.classList.remove('drag');
    addFiles(Array.from(event.dataTransfer.files));
  };
  $('#analyze').onclick = () => analyze(refreshStatus);
  $('#clear').onclick = () => { batch.clear(); group = $('#group').value = 'Same plant'; activity = ''; total = 0; render(); };
  $('#csv').onclick = () => download(batchCsv(batch, groupName()), 'text/csv;charset=utf-8', 'tomato-batch.csv');
  document.querySelectorAll('[data-sample]').forEach(button => {
    button.onclick = () => {
      const selected = batch.items.find(item => item.reference?.key === button.dataset.sample);
      if (selected) {
        batch.remove(selected.id);
        activity = '';
        render();
      } else addReferences(samples.filter(sample => sample.key === button.dataset.sample));
    };
  });
  $('#all-references').onclick = () => addAvailable(controlled);
  $('#field-references').onclick = () => addAvailable(fieldReferences);
  $('#photo-list').onclick = event => {
    const button = event.target.closest('button[data-photo]');
    if (!button || busy) return;
    const item = batch.items.find(entry => entry.id === Number(button.dataset.photo));
    if (!item) return;
    if (button.dataset.action === 'remove') {
      batch.remove(item.id);
      activity = '';
      total = 0;
      render();
    } else {
      const observation = {file: item.name, group: groupName(), dataset_reference: item.reference, ...item.result};
      download(JSON.stringify(observation, null, 2), 'application/json', 'crop-screening.json');
    }
  };
  render();
}

async function addFiles(files) {
  if (busy || !limitsReady || !files.length) return;
  busy = true;
  total = 0;
  activity = 'Checking selected files…';
  render();
  try {
    let firstPhoto;
    for (const file of files) {
      const item = await batch.add(file);
      if (!firstPhoto && item?.url) firstPhoto = item;
    }
    if (firstPhoto) {
      activeBatchId = firstPhoto.id;
      magnified = false;
      $('.bench')?.scrollIntoView({block:'start'});
    } else {
      $('#photos-heading')?.focus();
    }
    activity = '';
  } catch (error) {
    activity = error.message;
  } finally {
    busy = false;
    render();
  }
}

function groupName() {
  return batch.items.some(item => item.reference) ? 'Demo batch · includes reference photos' : group;
}

function availableReferences(selection) {
  const selected = new Set(batch.items.map(item => item.reference?.key));
  return selection.filter(sample => !selected.has(sample.key)).slice(0, Math.max(0, batch.limit - batch.occupiedSlots));
}

function addAvailable(selection) {
  return addReferences(availableReferences(selection));
}

async function addReferences(selection) {
  if (busy || !limitsReady) return;
  busy = true;
  total = 0;
  activity = 'Loading reference photos…';
  render();
  const unavailable = [];
  for (const sample of selection) {
    if (batch.items.some(item => item.reference?.key === sample.key)) continue;
    try {
      const response = await fetch(sample.path, {signal: AbortSignal.timeout(10000)});
      if (!response.ok) throw Error();
      const file = new File([await response.blob()], sample.key + '-reference.jpg', {type: 'image/jpeg'});
      await batch.add(file, sample);
    } catch {
      unavailable.push(sample.name);
    }
  }
  activity = unavailable.length ? 'Could not load ' + unavailable.join(', ') : '';
  busy = false;
  render();
}

export function imageData(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(',')[1]);
    reader.onerror = () => reject(Error('Unable to read this photo. Choose it again.'));
    reader.readAsDataURL(file);
  });
}

async function sendPhoto(file) {
  return requestPrediction(await imageData(file));
}

export async function requestPrediction(data) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 30000);
  let response;
  let result;
  try {
    response = await fetch('/api/analyze', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image: data}), signal: controller.signal
    });
    if (response.ok) result = await response.json();
    else result = await response.json().catch(() => null);
  } catch {
    const reason = controller.signal.aborted ? 'The local model timed out.' :
      response ? 'The local server returned an incomplete response.' : 'The local server could not be reached.';
    throw new AnalysisInterrupted(reason);
  } finally {
    clearTimeout(timeout);
  }
  if (!response.ok) {
    const message = result?.error || `The local server returned HTTP ${response.status}.`;
    if (response.status >= 500 || response.status === 408 || response.status === 429) {
      throw new AnalysisInterrupted(message);
    }
    throw Error(message);
  }
  if (!['quality', 'model'].includes(result?.mode) || !Object.hasOwn(actions, result.decision?.action)) {
    throw new AnalysisInterrupted('The local model returned an unexpected response.');
  }
  if (result.mode === 'model' && (!labels.includes(result.label) || !Number.isFinite(result.confidence) ||
      ![...labels, 'unsure'].includes(result.prediction ?? result.label))) {
    throw new AnalysisInterrupted('The local model returned an incomplete prediction.');
  }
  return result;
}

async function analyze(refreshStatus, selectedId) {
  if (busy || !limitsReady) return;
  busy = true;
  try {
    if (!connected || batch.items.some(item => item.state === 'interrupted')) {
      total = 0;
      activity = 'Checking local model…';
      render();
      const status = await refreshStatus();
      setStatus(status);
      if (!connected) {
        activity = status.reason || 'Local model unavailable. Reconnect when the server is ready.';
        return;
      }
      if (batch.occupiedSlots > batch.limit) {
        activity = 'The batch limit changed. Remove extra photos to continue.';
        return;
      }
      if (!batch.remaining.length) {
        activity = 'Local model reconnected.';
        return;
      }
    }
    const interrupted = await batch.analyze(sendPhoto, (index, count, item) => {
      total = count;
      completed = index;
      activity = item ? `Analyzing ${index + 1} of ${count} · ${item.name}` : `Finished checking ${count} ${count === 1 ? 'photo' : 'photos'}.`;
      render();
    }, selectedId);
    if (interrupted) activity = `Batch paused. ${interrupted.error} Resume when the server is ready.`;
  } finally {
    busy = false;
    render();
  }
}

function render() {
  if (!$('#photo-list')) return;  // The evidence and workflow pages can stay open during a batch.
  const pending = batch.remaining.length;
  const paused = batch.items.some(item => item.state === 'interrupted');
  $('#model-status').textContent = !limitsReady ? 'Connecting to local model…' : paused ? 'Screening paused' :
    connected ? 'Local model connected' : 'Local model unavailable';
  updateFeature();
  $('#batch-limit').textContent = batch.limit;
  for (const button of document.querySelectorAll('#hero-upload, #choose, #camera, #group, [data-sample]')) button.disabled = busy || !limitsReady;
  const selected = new Set(batch.items.map(item => item.reference?.key));
  for (const button of document.querySelectorAll('[data-sample]')) {
    button.setAttribute('aria-pressed', String(selected.has(button.dataset.sample)));
  }
  for (const [id, selection, kind] of [['#all-references', controlled, 'controlled'], ['#field-references', fieldReferences, 'field']]) {
    const count = availableReferences(selection).length;
    const button = $(id);
    button.disabled = busy || !limitsReady || !count;
    button.textContent = count ? `Add ${count} ${kind} photo${count === 1 ? '' : 's'}` :
      selection.every(sample => selected.has(sample.key)) ? 'All selected' : 'Batch is full';
  }
  const excess = Math.max(0, batch.occupiedSlots - batch.limit);
  $('#analyze').disabled = busy || !limitsReady || (connected && (!pending || excess > 0));
  const count = `${pending} ${pending === 1 ? 'photo' : 'photos'}`;
  $('#analyze').textContent = paused ? `Resume ${count}` : !connected && limitsReady ?
    (pending ? `Reconnect and analyze ${count}` : 'Reconnect to model') : pending ? `Analyze ${count}` : 'Analyze photos';
  $('#clear').disabled = busy || (!batch.items.length && !batch.overLimit);
  $('#show-results').hidden = busy || !batch.items.some(item => item.result || item.state === 'failed');
  $('#csv').disabled = busy || !batch.items.length;
  $('#activity').textContent = excess ? `Remove ${excess} ${excess === 1 ? 'photo' : 'photos'} to meet the current batch limit.` : activity;
  $('#progress').hidden = !busy || !total;
  if (total) { $('#progress').max = total; $('#progress').value = completed; }
  $('#photo-count').textContent = batch.items.length ? `(${batch.items.length})` : '';
  $('#summary').innerHTML = summaryView();
  const opened = new Set(Array.from(document.querySelectorAll('#photo-list details[open]'), el => el.dataset.id));
  $('#photo-list').innerHTML = batch.items.length ? batch.items.map(item => photoView(item, opened.has(String(item.id)))).join('') :
    '<p class="empty-list">Your selected photos will appear here.</p>';
}

function summaryView() {
  if (!batch.items.length && !batch.overLimit) return '<dl class="batch-stats"><div><dt>Photos scored</dt><dd>0</dd></div><div><dt>Retakes</dt><dd>0</dd></div><div><dt>Expert reviews</dt><dd>0</dd></div></dl><p class="summary-empty">Add a leaf photo to start this batch.</p>';
  const s = summarize(batch.items);
  const modeled = Object.values(s.counts).some(count => count);
  const message = s.suspected ? 'Flagged for review · possible disease' :
    modeled ? 'Plant health remains unconfirmed' : 'No model predictions yet';
  const counts = Object.entries(s.counts).map(([code, count]) => `<div><dt>${names[code]}</dt><dd>${count}</dd></div>`).join('');
  return `<p>${esc(groupName())} · ${batch.items.length} ${batch.items.length === 1 ? 'entry' : 'entries'}</p>
    <dl class="batch-stats"><div><dt>Photos scored</dt><dd>${Object.values(s.counts).reduce((a,b) => a+b,0)}</dd></div><div><dt>Retakes</dt><dd>${s.retakes}</dd></div><div><dt>Expert reviews</dt><dd>${s.experts}</dd></div></dl>
    <p class="group-verdict ${s.suspected ? 'flagged' : ''}"><strong>${message}</strong></p>
    ${s.suspected ? '<p>A disease appeared in the original, mirrored or rotated view, or among the plausible conditions. Ask an expert to check this group.</p>' : ''}
    <h3>Predictions</h3><dl class="count-list">${counts}</dl>
    <h3>Follow-up</h3><dl class="count-list">
      <div><dt>Failures</dt><dd>${s.failures}</dd></div><div><dt>Duplicates skipped</dt><dd>${s.duplicates}</dd></div>
      ${s.pending ? `<div><dt>Awaiting results</dt><dd>${s.pending}</dd></div>` : ''}
    </dl>${batch.overLimit ? `<p class="error">${batch.overLimit} over the batch limit. Remove entries or start another batch to add those files.</p>` : ''}`;
}

export function fieldContext(result) {
  const h = result.historical_field;
  if (!h) return '';
  const label = names[result.label];
  const heading = 'Historical field check · ' + h.cohort_size + ' photos';
  const finding = h.predicted
    ? `The model called ${h.predicted} photos “${label}”. The reference label matched on ${h.matched} of them.`
    : `The model never predicted “${label}” in this check. There were ${h.reference_total} photos with that reference label.`;
  const falseAlarms = result.label !== 'healthy' && h.healthy_reference
    ? ` Of those ${h.predicted} photos, ${h.healthy_reference} had a healthy reference label.` : '';
  return `<p class="field-context"><strong>${esc(heading)}</strong><br>${esc(finding + falseAlarms)}</p>`;
}

function scoreBars(r) {
    const scores = Object.entries(r.probabilities ?? {})
      .filter(([, score]) => Number.isFinite(score) && score >= 0 && score <= 1)
      .sort(([, a], [, b]) => b - a)
      .map(([key, score]) => `<div><dt>${esc(names[key] ?? key)}</dt>
        <dd><span class="score-track" aria-hidden="true"><i style="width:${percent(score)}"></i></span>${percent(score)}</dd></div>`).join('');
    return `<dl class="score-bars" aria-label="Original view model scores">${scores}</dl>`;
}

function photoView(item, open) {
  const r = item.result;
  const thumb = item.url ? `<img class="photo-preview" src="${item.url}" alt="Preview of ${esc(item.name)}">` : '';
  const reference = item.reference ? `<p>${item.reference.training ? "Training photo" : "Dataset reference"} · ${esc(names[item.reference.label])}${r?.mode === 'model' && item.reference.label !== r.label ? ' · The top model label differs.' : ''}</p>` : '';
  let content;
  if (r?.mode === 'model') {
    const prediction = r.prediction ?? r.label;
    const details = (r.candidates ?? []).map(c => names[c] || c).join(', ') || 'None';
    content = `<div class="photo-prediction"><strong>${esc(names[prediction])}</strong><span>${prediction === 'unsure' ? esc(names[r.label]) + ' score' : 'Model score'} ${percent(r.confidence)}</span></div>
      <p><strong>${esc(actions[r.decision.action])}.</strong> ${esc(r.decision.reason)}</p>
      ${fieldContext(r)}
      <details data-id="${item.id}" ${open ? 'open' : ''}><summary>Prediction details</summary>
        <p>Original view · ${esc(names[r.label])}<br>Plausible conditions · ${esc(details)}</p>
        ${r.mirror_label ? `<p>Mirrored view · ${esc(names[r.mirror_label])}<br>90° rotation · ${esc(names[r.rotated_label])}<br>Scores below are for the original view. Matching views can still be wrong.</p>` : ""}
        ${Number.isFinite(r.score_threshold) ? `<p>Provisional unsure threshold · ${percent(r.score_threshold)}</p>` : ''}
        ${scoreBars(r)}<p>Model scores can be high on incorrectly classified field photos.</p>
        <button class="btn" data-action="json" data-photo="${item.id}">Download observation</button>
      </details>`;
  } else if (r?.mode === 'quality') {
    content = `<strong>Retake photo</strong><p>${esc(r.decision.reason)}</p><p>Prediction and score unavailable.</p>
      <button class="btn" data-action="json" data-photo="${item.id}">Download observation</button>`;
  } else if (item.state === 'interrupted') {
    content = `<strong>Analysis interrupted</strong><p>${esc(item.error)}</p>`;
  } else if (item.state === 'failed') {
    content = `<strong>Skipped · analysis unavailable</strong><p class="error">${esc(item.error)}</p>`;
  } else {
    content = `<p>${item.state === 'analyzing' ? 'Analyzing…' : 'Ready to analyze'}</p>`;
  }
  return `<article class="photo-row">${thumb}<div class="photo-info"><h3>${esc(item.name)}</h3>${reference}
    ${item.duplicateCount ? `<p>${item.duplicateCount} identical ${item.duplicateCount === 1 ? 'copy' : 'copies'} skipped.</p>` : ''}
    ${content}</div><button class="btn remove-photo" data-action="remove" data-photo="${item.id}" ${busy ? 'disabled' : ''}
    aria-label="Remove ${esc(item.name)}">Remove</button></article>`;
}

function download(text, type, filename) {
  const url = URL.createObjectURL(new Blob([text], {type}));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
