const classNames = {early_blight: 'Early blight', healthy: 'Healthy', late_blight: 'Late blight', septoria: 'Septoria leaf spot'};
const esc = value => String(value ?? '').replace(/[&<>"']/g, char =>
  ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[char]));
const percent = value => Number.isFinite(value) ? (value * 100).toFixed(1) + '%' : 'Unmeasured';
const decimal = value => Number.isFinite(value) ? value.toFixed(3) : 'Unmeasured';

function scoreCard(title, cohort, source) {
  return `<section class="metric"><h2>${title}</h2>
    <p class="metric-value">${percent(cohort.accuracy)} <small>accuracy</small></p>
    <p>${cohort.count} ${source} photos · Macro-F1 ${decimal(cohort.macro_f1)}</p></section>`;
}

function classRecall(cohort) {
  return cohort.class_order.map((label, index) => {
    const row = cohort.confusion_matrix[index];
    const total = row.reduce((sum, n) => sum + n, 0);
    const correct = row[index];
    const share = total ? correct / total : null;
    return `<div class="recall-row"><span>${esc(classNames[label] ?? label)}</span>
      <div class="meter" aria-hidden="true"><i style="width:${share * 100}%"></i></div>
      <strong>${correct} / ${total}</strong><small>${percent(share)}</small></div>`;
  }).join('');
}

async function errorGallery(panel, report) {
  try {
    const response = await fetch('field-errors/examples.json');
    if (!response.ok) throw Error();
    const gallery = await response.json();
    if (gallery.model_sha256 !== report.field.model_sha256 || !report.field.historical_benchmark_reused) return;
    const cards = gallery.examples.map((row, index) => `<article>
      <img src="field-errors/${esc(row.id)}.jpg" alt="PlantDoc tomato leaf, field example ${index + 1}">
      <h3>Field photo ${index + 1}</h3>
      <p>Dataset label · ${esc(classNames[row.label])}</p>
      <p>Model top class · ${esc(classNames[row.predicted])} (${percent(row.confidence)})</p>
      <p><strong>${row.decision.action === 'recapture' ? 'Retake' : 'Expert review'}</strong> · ${esc(row.decision.reason)}</p>
      <a href="${esc(row.source_url)}">Original photo ↗</a></article>`).join('');
    panel.innerHTML = `<summary>Field error gallery · ${gallery.examples.length} photos</summary>
      <p>Every historical photo labelled healthy that the model called early blight. The score comes from the original prediction. The next step comes from replaying that photo with capture checks, orientation checks and a ${percent(gallery.score_threshold)} score threshold.</p>
      <div class="error-gallery">${cards}</div>
      <p>Photos from the <a href="https://github.com/pratikkayal/PlantDoc-Dataset">PlantDoc dataset</a>, used under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Previews are resized copies.</p>`;
    panel.hidden = false;
  } catch {
    panel.innerHTML = '<summary>Field error gallery unavailable</summary><p>Refresh to load the saved examples.</p>';
    panel.hidden = false;
  }
}

async function fieldReplay(panel, report) {
  try {
    const response = await fetch('field-replay.json');
    if (!response.ok) return;
    const replay = await response.json();
    const r = replay.historical_field;
    if (!report.field.historical_benchmark_reused || !replay.model_sha256 ||
        replay.model_sha256 !== report.field.model_sha256 || r.photos !== report.field.known.count) return;
    panel.innerHTML = `<h2>How often did the model say Unsure?</h2>
      <p>On the historical field photos, the ${percent(replay.score_threshold)} score threshold alone flagged
      <strong>${r.unsure_score_only} / ${r.photos} (${percent(r.unsure_score_only/r.photos)})</strong>.
      With orientation checks, <strong>${r.unsure_with_orientation} / ${r.photos} (${percent(r.unsure_with_orientation/r.photos)})</strong> were unsure.</p>
      <p>Orientation checks flagged ${r.newly_flagged_errors} more errors and ${r.newly_flagged_correct} correct predictions.
      ${r.errors_still_above_threshold_with_agreement} incorrect predictions passed both checks.</p>
      <div class="table-wrap"><table><thead><tr><th>Field errors</th><th>Original label</th><th>After checks</th></tr></thead>
        <tbody><tr><th>Healthy called diseased</th><td>${r.label_healthy_as_disease} / ${r.healthy_count}</td><td>${r.prediction_healthy_as_disease} / ${r.healthy_count}</td></tr>
        <tr><th>Diseased called healthy</th><td>${r.label_disease_as_healthy} / ${r.photos-r.healthy_count}</td><td>${r.prediction_disease_as_healthy} / ${r.photos-r.healthy_count}</td></tr></tbody></table></div>
      <p>Both columns use all photos in each reference group. ${r.healthy_unsure} healthy leaves were unsure. This replay excludes camera quality checks.</p>`;
    panel.hidden = false;
  } catch {
    // The original evaluation remains available without an orientation replay.
  }
}

async function showCandidate(panel, report) {
  try {
    const response = await fetch('/api/evaluation/dinov2');
    if (!response.ok) throw Error();
    const run = await response.json();
    if (run.baseline_sha256 !== report.field.model_sha256 ||
        run.source_manifest_sha256 == null ||
        JSON.stringify(run.class_order) !== JSON.stringify(report.field.known.class_order) ||
        JSON.stringify(run.historical_baseline.confusion_matrix) !== JSON.stringify(report.field.known.confusion_matrix)) return;

    const healthy = run.class_order.indexOf('healthy');
    function counts(cohort) {
      const matrix = cohort.confusion_matrix;
      const support = matrix[healthy].reduce((a, b) => a + b, 0);
      return [
        [matrix[healthy][healthy], support],
        [cohort.diseased_called_healthy, cohort.count - support],
        [cohort.correct, cohort.count]
      ];
    }
    const live = counts(run.historical_baseline);
    const candidate = counts(run.historical_field);
    live.push([report.controlled.after.confusion_matrix.reduce((n, row, i) => n + row[i], 0), report.controlled.after.count]);
    candidate.push([run.controlled_test.correct, run.controlled_test.count]);
    const measures = ['Healthy field leaves recognized', 'Diseased field leaves called healthy', 'All field photos correct', 'Controlled test photos correct'];
    panel.innerHTML = `<h2>Would DINOv2 recognize more healthy leaves?</h2>
      <p>We tested a classifier fitted on ${run.train_count} training photos. The field comparison uses the original top prediction on the same historical photos.</p>
      <div class="table-wrap"><table><thead><tr><th scope="col">Measure</th><th scope="col">Live MobileNetV3</th><th scope="col">Experimental DINOv2</th></tr></thead>
      <tbody>${measures.map((name,i) => `<tr><th scope="row">${name}</th><td>${live[i].join(' / ')}</td><td>${candidate[i].join(' / ')}</td></tr>`).join('')}</tbody></table></div>
      <p>The candidate needs calibration and evaluation on fresh field photos before deployment.</p>
      <a href="/api/evaluation/dinov2">View the per-photo results ↗</a>`;
    panel.hidden = false;
  } catch {
    panel.textContent = 'The experimental model comparison is currently unavailable.';
    panel.hidden = false;
  }
}

export async function showEvidence(container) {
  try {
    const response = await fetch('/api/evaluation');
    if (!response.ok) throw Error();
    const report = await response.json();
    if (!report.available) {
      container.textContent = 'No evaluation is available for this model.';
      return;
    }
    const controlled = report.controlled.after;
    const field = report.field.known;
    const index = field.class_order.indexOf('healthy');
    const healthy = field.confusion_matrix[index];
    const support = healthy.reduce((sum, n) => sum + n, 0);
    const rows = [
      ['Prediction-set coverage', percent(report.controlled.set_coverage), percent(report.field.set_coverage)],
      ['Average set size', decimal(report.controlled.average_set_size), decimal(report.field.average_set_size)],
      ...[['Calibration error (ECE)', 'ece'], ['Negative log likelihood', 'nll'], ['Brier score', 'brier'], ['Risk–coverage area', 'aurc']]
        .map(([name, key]) => [name, decimal(controlled[key]), decimal(field[key])])
    ];
    container.innerHTML = `<div class="metric-strip">
      ${scoreCard('Controlled test', controlled, 'controlled')}
      ${scoreCard(report.field.historical_benchmark_reused ? 'Historical field check' : 'Field check', field, 'field-style')}
      <section class="metric finding"><h2>Healthy field leaves · live model</h2>
        <p class="metric-value">${healthy[index]} <em>of</em> ${support}</p><p>Correctly recognized as healthy.</p></section>
    </div>
    <section hidden class="panel body model-comparison"></section>
    <section class="panel recall-panel"><div class="chart-heading"><div><h2>Recall by leaf class</h2>
      <p>Correct original-view predictions for each reference label, before quality and uncertainty checks.</p></div>
      <div class="switch" role="group" aria-label="Photo source">
        <button type="button" data-cohort="field" aria-pressed="true">Field</button>
        <button type="button" data-cohort="controlled" aria-pressed="false">Controlled</button>
      </div></div><div id="class-recall" aria-live="polite"></div></section>
    <details open hidden class="panel evidence-detail historical-errors"></details>
    <section hidden class="panel body section field-replay"></section>
    <section class="interpretation"><div><h2>What the field check tells us</h2>
      <p>${esc(report.caveat)} ${esc(report.calibration_caveat)}</p><a href="#pairs">Compare backgrounds on one leaf →</a></div>
      <div><h3>Unfamiliar diseases</h3><p>The energy score reached <strong>${decimal(report.field.unknown_energy_auroc)} AUROC</strong> with ${report.field.unknown_count} unfamiliar-disease photos. The app has no validated rejection threshold.</p></div></section>
    <details class="panel evidence-detail"><summary>Calibration measurements</summary>
      <div class="table-wrap"><table><thead><tr><th>Measure</th><th>Controlled</th><th>Field</th></tr></thead><tbody>
        ${rows.map(([name,a,b]) => `<tr><th scope="row">${name}</th><td>${a}</td><td>${b}</td></tr>`).join('')}
      </tbody></table></div><p>The target coverage was 90%. The scanner uses LAC. The APS comparison on the controlled set had ${percent(report.aps_comparison.set_coverage)} coverage with ${decimal(report.aps_comparison.average_set_size)} labels per set on average.</p></details>
    <details class="panel evidence-detail"><summary>Model and evaluation protocol</summary>
      <p>${esc(report.model)} · ${esc(report.version)}. The study used ${report.training_count} training, ${report.validation_count} validation, ${report.temperature_count} temperature-fitting, ${report.conformal_count} conformal-calibration and ${report.policy_count} policy-development photos.</p>
      <ul>${report.field.limits.map(note => `<li>${esc(note)}</li>`).join('')}</ul>
      <a class="btn" href="/api/evaluation" target="_blank" rel="noopener">Open full evaluation ↗</a></details>`;
    showCandidate(container.querySelector('.model-comparison'), report);
    errorGallery(container.querySelector('.historical-errors'), report);
    fieldReplay(container.querySelector('.field-replay'), report);
    const chart = container.querySelector('#class-recall');
    chart.innerHTML = classRecall(field);
    const buttons = container.querySelectorAll('[data-cohort]');
    for (const button of buttons) {
      button.onclick = () => {
        for (const option of buttons) option.setAttribute('aria-pressed', String(option === button));
        chart.innerHTML = classRecall(button.dataset.cohort === 'field' ? field : controlled);
      };
    }
  } catch {
    container.textContent = 'The evaluation could not be loaded. Refresh the page to try again.';
  }
}
