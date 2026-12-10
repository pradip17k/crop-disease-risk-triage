import {fieldReferences} from './field-references.mjs';
import {imageData} from './scanner.mjs';

const labels = {healthy:'Healthy', early_blight:'Early blight', late_blight:'Late blight', septoria:'Septoria leaf spot', uncertain:'Uncertain', unsure:'Unsure'};
let page;

async function api(path, data) {
  const response = await fetch('/api/collection' + path, data ? {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)
  } : {});
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    throw Error(problem.error || 'The local collection could not be opened.');
  }
  return response.json();
}

function build() {
  const root = document.createElement('div');
  root.className = 'collection-page';
  root.innerHTML = `<h1>Field collection</h1>
    <p>Save tomato photos from a field visit and record what you observed on each leaf.</p>
    <details class="panel evidence-detail"><summary>Browse 25 archived field photos</summary>
      <p>PlantDoc reference labels. Open a photo for a full-size view, or select examples in the <a href="#scanner">leaf scanner</a>.</p>
      <div class="sample-grid">${fieldReferences.map(photo => `<a class="sample-card" href="${photo.path}" target="_blank" rel="noopener">
        <img loading="lazy" src="${photo.path}" alt="" width="256" height="256"><span>${photo.name}</span></a>`).join('')}</div>
      <a href="samples/credits.json">PlantDoc photo credits · CC BY 4.0</a></details>
    <section class="panel body"><h2>Record a plant</h2>
      <p id="capture-milestone" role="status">Loading fresh capture count…</p>
      <form id="capture-form"><fieldset><div class="pair-grid">
        <label>Visit date<input name="date" type="date" required></label>
        <label>Session ID<input name="session_id" maxlength="100" placeholder="e.g. north-plot-dec06" required></label>
        <label>Plant ID<input name="plant_id" maxlength="100" placeholder="e.g. north-plot-plant-07" required></label>
        <label>Tomato photos<input name="files" type="file" multiple accept="image/jpeg,image/png,image/webp"></label>
        <label>Take a photo<input name="camera" type="file" capture="environment" accept="image/*"></label>
      </div><p>Use the same plant ID on return visits. Give each field visit its own session ID. Choose original photos against the natural field background.</p>
      <button class="btn" type="submit">Save photos</button></fieldset></form>
      <p id="upload-note" role="status"></p><ul id="file-errors"></ul>
    </section>
    <section class="panel body section"><h2>Field coverage by label</h2>
      <p>Photos linked by a plant or visit count as one group. Each group can appear under several labels.</p>
      <div class="table-wrap"><table><thead><tr><th scope="col">First review</th><th scope="col">Photos</th><th scope="col">Groups with predictions hidden</th></tr></thead>
      <tbody id="coverage-rows"></tbody></table></div>
      <p id="coverage-status" role="status"></p>
      <p>These counts track collection progress. Grouping and overlap still need review before a split.</p></section>
    <section class="panel body section"><h2>Review collected photos</h2>
      <p id="counts" aria-live="polite"></p><label id="choose-wrap" hidden>Choose a photo<select id="choose"></select></label>
      <div id="selected" hidden><img id="capture-preview" alt="Selected tomato field capture">
      <p id="reveal-impact"></p><form id="review-form"><fieldset><label>Reference label<select name="label" required><option value="">Choose your observation</option></select></label>
      <label>Reviewed by<input name="reviewer" maxlength="100" required></label>
      <label>Evidence for your decision<textarea name="evidence" maxlength="1000" required></textarea></label>
      <p>Choose Uncertain if the photo cannot support a label. Saving locks this first observation.</p>
      <button class="btn" type="submit">Save first review</button></fieldset></form>
      <div id="recorded" hidden><p id="reference"></p>
      <button id="reveal" class="btn" type="button">Reveal model prediction</button></div></div>
      <p id="review-note" role="status"></p>
    </section>`;
  const el = key => root.querySelector('#' + key);
  const capture = el('capture-form'), review = el('review-form'), select = el('choose');
  for (const [key, label] of Object.entries(labels)) {
    if (key !== 'unsure') review.elements.label.add(new Option(label, key));
  }
  const now = new Date();
  capture.elements.date.value = new Date(now - now.getTimezoneOffset()*60000).toISOString().slice(0,10);
  let photos = [];
  function impact(photo) {
    el('reveal-impact').textContent = photo.group_exposed
      ? 'A prediction has been exposed in this group. Its linked photos are excluded from future frozen splits.'
      : 'Getting a prediction in the scanner or here excludes this group from future frozen splits (' + photo.group_photos + (photo.group_photos === 1 ? ' photo).' : ' linked photos).');
  }
  async function updateCoverage() {
    const data = await api('');
    photos = data.photos;
    const remaining = Math.max(0, 25 - photos.length);
    el('capture-milestone').textContent = remaining
      ? 'First 25 fresh field photos · ' + photos.length + ' saved, ' + remaining + ' to collect. Include different plants and visits.'
      : 'First 25 fresh field photos collected · ' + photos.length + ' saved in total.';
    const c = data.coverage;
    el('coverage-rows').replaceChildren(...Object.keys(labels).filter(key => key in c.by_label).map(key => {
      const row = document.createElement('tr');
      const label = document.createElement('th');
      label.scope = 'row';
      label.textContent = labels[key];
      row.append(label);
      row.insertCell().textContent = c.by_label[key].photos;
      row.insertCell().textContent = c.by_label[key].unrevealed_groups;
      return row;
    }));
    el('coverage-status').textContent = c.groups + ' linked groups · ' + c.exposed_groups +
      ' already exposed · ' + c.pending + ' photos awaiting review · ' + c.uncertain + ' labelled uncertain';
    return data;
  }
  function show(preserveDraft = false) {
    const photo = photos.find(p => p.id === select.value);
    el('selected').hidden = !photo;
    el('review-note').textContent = '';
    if (!photo) return;
    impact(photo);
    el('capture-preview').src = '/api/collection/photo/' + photo.id;
    review.hidden = Boolean(photo.label);
    if (!preserveDraft) {
      review.elements.label.value = '';
      review.elements.evidence.value = '';
    }
    el('recorded').hidden = !photo.label;
    el('reference').textContent = 'Saved reference label · ' + (labels[photo.label] || '');
  }
  async function refresh(preferred, preserveDraft = false) {
    const data = await updateCoverage();
    const keep = preferred || select.value;
    select.replaceChildren(...photos.map(p => new Option(
      [p.plant_id, p.session_id, p.day, p.id.slice(0,8), p.label ? 'review saved' : 'awaiting review'].join(' · '), p.id)));
    if (photos.some(p => p.id === keep)) select.value = keep;
    el('counts').textContent = photos.length + ' photos from ' + data.plants + ' distinct plants across ' + data.sessions + ' sessions.';
    el('choose-wrap').hidden = !photos.length;
    show(preserveDraft && keep === select.value);
  }
  select.onchange = () => show();
  capture.onsubmit = async event => {
    event.preventDefault();
    const f = capture.elements;
    const files = [...f.files.files, ...f.camera.files];
    const note = el('upload-note'), errors = el('file-errors');
    errors.replaceChildren();
    if (!files.length) { note.textContent = 'Choose or take a photo first.'; return; }
    const info = {crop:'Tomato',date:f.date.value, plant_id:f.plant_id.value, session_id:f.session_id.value};
    let added = 0, duplicates = 0, first;
    capture.querySelector('fieldset').disabled = true;
    try {
      for (const [index, file] of files.entries()) {
        note.textContent = 'Saving ' + (index + 1) + ' of ' + files.length + '…';
        try {
          if (file.size > 5*1024*1024) throw Error('Choose a photo up to 5 MiB.');
          const result = await api('/add', {...info,image:await imageData(file)});
          first ||= result.id;
          if (result.added) added++; else duplicates++;
        } catch (error) {
          const item = document.createElement('li');
          item.textContent = file.name + ' — ' + error.message;
          errors.append(item);
        }
      }
      if (first) await refresh(first);
      note.textContent = added + ' saved · ' + duplicates + ' duplicates · ' + errors.childElementCount + ' skipped';
      f.files.value = ''; f.camera.value = '';
    } catch (error) { note.textContent = error.message; }
    finally { capture.querySelector('fieldset').disabled = false; }
  };
  review.onsubmit = async event => {
    event.preventDefault();
    const id = select.value, data = Object.fromEntries(new FormData(review));
    const fields = review.querySelector('fieldset');
    fields.disabled = select.disabled = true;
    try {
      await api('/review', {...data,id});
      await refresh(id);
    } catch (error) { el('review-note').textContent = error.message; }
    finally { fields.disabled = select.disabled = false; }
  };
  el('reveal').onclick = async () => {
    const id = select.value;
    el('reveal').disabled = true;
    el('review-note').textContent = 'Running the local model…';
    try {
      const result = await api('/reveal', {id});
      if (id !== select.value) return;
      const prediction = result.mode === 'quality' ? 'Retake requested.' :
        'Screening result · ' + labels[result.prediction] + '. Top class · ' + labels[result.label] +
        ' (' + (100*result.confidence).toFixed(1) + '%).';
      el('review-note').textContent = prediction + ' ' + result.decision.reason;
    } catch (error) { if (id === select.value) el('review-note').textContent = error.message; }
    finally {
      // A response can be lost after the server commits the exposure.
      try {
        await updateCoverage();
        const current = photos.find(photo => photo.id === select.value);
        if (current) impact(current);
      } catch { el('coverage-status').textContent = 'Refresh the page to update group exposure counts.'; }
      el('reveal').disabled = false;
    }
  };
  return {root, refresh: () => refresh(null, true).catch(error => { el('counts').textContent = error.message; })};
}

export function collection() {
  page ||= build();
  document.querySelector('#app').replaceChildren(page.root);
  page.refresh();
}
