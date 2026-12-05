import {imageData} from './scanner.mjs';

let form;
const views = ['natural', 'plain'];
const label = code => code.replaceAll('_', ' ');
const score = value => (100 * value).toFixed(1);

export function pairs() {
  const app = document.querySelector('#app');
  if (form) return app.replaceChildren(form);
  form = document.createElement('form');
  form.className = 'panel body pair-study';
  form.innerHTML = `
    <h1>Compare backgrounds</h1>
    <p>Photograph the same healthy tomato leaf twice. Hold the camera steady and slide a plain card behind the leaf for the second shot. Keep the distance, angle and light as similar as possible.</p>
    <fieldset>
      <div class="pair-grid">
        ${views.map(view => `<label class="upload">${view === 'natural' ? 'Natural' : 'Plain'} background
          <input type="file" name="${view}" accept="image/jpeg,image/png,image/webp" required>
          <img hidden alt="${view} background preview"></label>`).join('')}
        ${[['plant_id','Plant ID'],['session_id','Capture session ID'],['leaf_id','Leaf ID'],['label_evidence','Who verified the healthy label and how?']].map(([key,name]) =>
          `<label>${name}<input name="${key}" required maxlength="500"></label>`).join('')}
      </div>
      <label><input name="verified" type="checkbox" required> Both photos show the same independently verified healthy leaf. These are fresh study photos, separate from any reserved test set.</label>
      <p>Use unique IDs and reuse them for related photos. This computer saves the IDs, verification note, scores and file hashes. Photos stay in memory. Matching captures are excluded from future local splits.</p>
      <button class="btn primary" type="submit">Compare both photos</button>
    </fieldset>
    <div role="status" class="section"></div>`;
  const output = form.querySelector('[role=status]');
  form.oninput = event => {
    output.replaceChildren();
    const input = event.target;
    if (input.type !== 'checkbox') form.elements.verified.checked = false;
    if (input.type !== 'file') return;
    const image = input.nextElementSibling;
    if (image.src) URL.revokeObjectURL(image.src);
    const file = input.files[0];
    image.hidden = !file || file.size > 5 * 1024 * 1024;
    input.setCustomValidity(file && image.hidden ? 'Use a photo up to 5 MiB.' : '');
    if (!image.hidden) image.src = URL.createObjectURL(file);
  };
  form.onsubmit = async event => {
    event.preventDefault();
    const data = Object.fromEntries(new FormData(form));
    data.verified = form.elements.verified.checked;
    const controls = form.querySelector('fieldset');
    controls.disabled = true;
    output.textContent = 'Checking both photos…';
    try {
      for (const view of views) data[view] = await imageData(data[view]);
      const response = await fetch('/api/compare-backgrounds', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify(data), signal:AbortSignal.timeout(30000)
      });
      const record = await response.json();
      if (!response.ok) throw Error(record.error);
      const delta = record.plain.probabilities.healthy - record.natural.probabilities.healthy;
      output.innerHTML = `<h2>Healthy score changed by ${delta > 0 ? '+' : ''}${score(delta)} percentage points</h2>
        <p>Plain minus natural. A single pair cannot establish what caused the change.</p>
        <div class="pair-grid">${views.map(view => {
          const r = record[view];
          return `<section><h3>${view === 'natural' ? 'Natural' : 'Plain'} background</h3>
            <p>Healthy score ${score(r.probabilities.healthy)}%<br>Top label · ${label(r.label)} (${score(r.confidence)}%)<br>Scanner result · ${label(r.prediction)}</p></section>`;
        }).join('')}</div>`;
      const link = document.createElement('a');
      link.download = 'background-comparison.json';
      link.href = 'data:application/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(record, null, 2));
      link.textContent = 'Download comparison';
      output.append(link);
    } catch (error) {
      output.textContent = error.message || 'Comparison failed. Check the local server and try again.';
    } finally {
      controls.disabled = false;
    }
  };
  app.replaceChildren(form);
}
