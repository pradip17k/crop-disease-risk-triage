import {collection} from './collection.mjs';
import {pairs} from './pairs.mjs';
import {specimens} from './specimens.mjs';
import {showEvidence} from './evidence.mjs';
import {mountScanner} from './scanner.mjs';
const $=s=>document.querySelector(s),esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let ready = false;
let modelStatus = null;
function scanner() { mountScanner(modelStatus, refreshStatus); }
const heading = (title, text) => `<section class="intro"><div class="hero-copy"><h1>${title}</h1><p>${text}</p></div>${specimens()}</section>`;
function flow(){
 const stages=[
  ['01','Leaf photograph','WORKING','Upload your own photo or load a real reference. Tomato is the trained crop; paddy and corn are future work.'],
  ['02','Capture check','WORKING · HEURISTIC','Check size, exposure and detail. Transparent or checkerboard cutouts request an original photo. A pass does not prove the image is a supported leaf.'],
  ['03','Disease classifier',ready?'LIVE PILOT':'NOT CONNECTED',ready?'MobileNetV3-Small returns four tomato class scores. Known field-image mistakes are recorded, not hidden.':'A trained model bundle must be connected before prediction.'],
  ['04','Calibrated confidence','WORKING · SOURCE DATA','Temperature scaling is fitted on a separate source partition. A high score can still be wrong, particularly on field images.'],
  ['05','Conformal label set','WORKING · LAC','Generate plausible labels using a separate conformal calibration set. One label is not a correctness guarantee; field shift can break coverage assumptions.'],
  ['06','Unfamiliar-input check','NOT VALIDATED','Energy scoring exists, but the pilot does not reliably distinguish unseen conditions. No fitted live rejection cutoff is claimed.'],
  ['07','Triage decision','TWO ACTIVE OUTCOMES','Failed capture or ambiguity requests recapture. Unsupported/unvalidated cases request expert review. Management guidance stays disabled.'],
  ['08','Evidence & iteration','MEASURED PILOT','Compare controlled and field-style results, inspect class errors and improve training using development data. Keep final tests separate.']
 ];
 $('#app').innerHTML=heading('How screening works', 'Follow a leaf photo through the local model, from image quality checks to a retake or expert review.')+
 `<div class="flow">${stages.map(([n,t,status,p])=>`<article class="flow-node"><div class="num">${n}</div><span class="flow-status">${status}</span><h3>${t}</h3><p>${p}</p></article>`).join('')}</div><div class="outcomes"><section class="advice"><span class="label">PROPOSED · NOT ENABLED</span><h3>Basic guidance</h3><p>Requires evaluated reliability thresholds and a curated management reference. No automatic treatment advice is currently generated.</p></section><section class="advice recapture"><span class="label">ACTIVE</span><h3>Recapture</h3><p>Improve image capture or add a clearer view when multiple conditions remain plausible. Continued uncertainty should be reviewed by an expert.</p></section><section class="advice expert"><span class="label">ACTIVE</span><h3>Expert verification</h3><p>Current pilot predictions need verification because field performance and unfamiliar-input rejection remain inadequate.</p></section></div><section class="panel body"><h2>How we improve the model</h2><div class="research-lanes"><div><span class="label">DATA</span><p>Public originals → provenance & leaf groups → duplicate checks → frozen role assignments</p></div><div><span class="label">LEARNING</span><p>Training → validation-only checkpoint selection → probability calibration → conformal calibration</p></div><div><span class="label">EVIDENCE</span><p>Reserved policy data → untouched evaluation → class/domain error analysis → next documented experiment</p></div></div><p><strong>Current experiment:</strong> the expanded tomato source-v2 pilot is trained, exported and connected. It uses 475 training images and limited feature fine-tuning. Field reliability remains inadequate; version 1 and its failures are preserved.</p><p><strong>Next experiment · data audit:</strong> 4,604 candidate images are inventoried from three public datasets, including 905 labelled healthy. The first 834 files have been audited, including 255 labelled healthy. The review ledger now contains 726 candidates, including 31 healthy-labelled photos with natural backgrounds. Each candidate still needs evidence for its label and capture group before split assignment and retraining.</p><a class="btn" href="#evidence">Inspect measured evidence →</a></section><section class="panel body section"><h2>Crop roadmap</h2><div class="table-wrap"><table><thead><tr><th>Crop</th><th>Actual status</th><th>Next gate</th></tr></thead><tbody><tr><td>Tomato</td><td>Trained pilot · four classes</td><td>Improve field generalization and evaluated rejection</td></tr><tr><td>Paddy / rice</td><td>Future work · no model</td><td>Verify original images, class mapping and independent splits</td></tr><tr><td>Corn / maize</td><td>Future work · no model</td><td>Audit compatible source/field data and leaf grouping</td></tr></tbody></table></div></section>`;
}

function evidence() {
  $('#app').innerHTML = heading('Research &amp; evidence', 'How well does the tomato model recognize leaves outside controlled conditions? Compare the results by photo source and leaf class.') +
    '<div id="measurements" aria-live="polite">Loading evaluation…</div>';
  showEvidence($('#measurements'));
}

function route(){const key=['scanner','flow','evidence','pairs','collection'].includes(location.hash.slice(1))?location.hash.slice(1):'scanner';document.title = ({collection:'Field collection',pairs:'Compare backgrounds',scanner:'Leaf scanner',flow:'Project flow',evidence:'Research & evidence'}[key]) + ' · CropCare';({scanner,flow,evidence,pairs,collection}[key])();document.querySelectorAll('nav a').forEach(a=>{a.classList.toggle('active',a.hash===`#${key}`);if(a.hash===`#${key}`)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});}
window.addEventListener('hashchange', () => { route(); window.scrollTo(0, 0); });
document.querySelector('.skip').onclick = event => { event.preventDefault(); $('#app').focus(); };
route();
async function refreshStatus() {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 10000);
  try {
    const response = await fetch('/api/status', {signal: controller.signal});
    if (!response.ok) throw Error('Status unavailable');
    modelStatus = await response.json();
    if (typeof modelStatus?.model_connected !== 'boolean') throw Error('Invalid status');
  } catch {
    modelStatus = {model_connected: false, reason: 'Start the local server and reconnect.'};
  } finally {
    clearTimeout(timeout);
  }
  ready = modelStatus.model_connected;
  return modelStatus;
}
refreshStatus().then(route);
