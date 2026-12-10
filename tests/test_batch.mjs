import test from 'node:test';
import assert from 'node:assert/strict';
import {AnalysisInterrupted, PhotoBatch, summarize, batchCsv} from '../web/batch.mjs';

function photo(name, byte = 1) {
  return new File([new Uint8Array([255, 216, 255, byte])], name, {type: 'image/jpeg'});
}
function model(label, prediction = label, candidates = [label]) {
  return {
    mode: 'model', label, prediction, candidates, confidence: 0.65, score_threshold: 0.7,
    decision: {action: 'expert', reason: 'Verify this photo.'}
  };
}
test('identical bytes count once across filenames and re-selections, including at capacity', async () => {
  const batch = new PhotoBatch(1);
  await batch.add(photo('first.jpg'));
  await batch.add(photo('renamed.jpeg'), {label: 'healthy'});
  await batch.add(photo('different.jpg', 2));
  await batch.add(photo('different-copy.jpg', 2));
  assert.equal(batch.items.length, 1);
  assert.equal(batch.items[0].duplicateCount, 1);
  assert.equal(batch.items[0].reference.label, 'healthy');
  assert.equal(batch.overLimit, 1);
  assert.match(batch.items[0].digest, /^[0-9a-f]{64}$/);
  const previous = batch.items[0].id;
  batch.remove(previous);
  await batch.add(photo('renamed.jpeg'));
  assert.notEqual(batch.items[0].id, previous);
  assert.equal(batch.items[0].duplicateCount, 0);
  assert.equal(summarize(batch.items).duplicates, 0);
  batch.remove(batch.items[0].id);
  await batch.add(photo('different.jpg', 2));
  assert.equal(batch.overLimit, 0);
  batch.clear();
  assert.deepEqual(batch.items, []);
  assert.equal(batch.overLimit, 0);
});
test('skip oversized, unsupported and unreadable photos without consuming upload slots', async () => {
  let inspected = 0;
  const batch = new PhotoBatch(1, async () => {
    if (++inspected === 1) throw Error('Corrupt photo');
  });
  await batch.add(new File(['hello'], 'bad.jpg'));
  await batch.add(new File(['hello'], 'bad-copy.jpg'));
  await batch.add(new File([new Uint8Array(5 * 1024 * 1024 + 1)], 'oversize.jpg'));
  await batch.add(photo('broken.jpg'));
  await batch.add(photo('valid.jpg', 2));
  assert.equal(batch.overLimit, 0);
  assert.deepEqual(batch.items.map(item => item.state), ['failed', 'failed', 'failed', 'pending']);
  assert.equal(summarize(batch.items).failures, 3);
  assert.equal(summarize(batch.items).duplicates, 1);
  assert.equal(batch.items[2].url, '');
  batch.clear();
});
test('batch runs sequentially, continues after failure, and preserves finished results across additions', async () => {
  const batch = new PhotoBatch();
  for (let n = 0; n < 3; n++) await batch.add(photo(`${n}.jpg`, n));
  let calls = 0;
  let inFlight = 0;
  const progress = [];
  const send = async () => {
    assert.equal(++inFlight, 1);
    await Promise.resolve();
    inFlight--;
    calls++;
    if (calls === 1) throw Error('Read error');
    if (calls === 2) return {mode: 'quality', decision: {action: 'recapture', reason: 'Too dark'}};
    return model('early_blight', 'unsure');
  };
  await batch.analyze(send, (done, total) => progress.push([done, total]));
  await batch.analyze(send, () => {});
  assert.equal(calls, 3);
  assert.deepEqual(progress, [[0, 3], [1, 3], [2, 3], [3, 3]]);
  assert.deepEqual(batch.items.map(item => item.state), ['failed', 'done', 'done']);
  const s = summarize(batch.items);
  assert.equal(s.suspected, true);
  assert.equal(s.counts.unsure, 1);
  assert.equal(s.counts.early_blight, 0);
  assert.deepEqual([s.retakes, s.experts, s.failures, s.pending], [1, 1, 1, 0]);
  await batch.add(photo('later.jpg', 4));
  await batch.analyze(send, () => {});
  assert.equal(calls, 4);
  batch.clear();
});
test('group review considers supported disease in the plausible set even when the top label is healthy', () => {
  function summary(result) {
    return summarize([{state: 'done', duplicateCount: 0, result}]);
  }
  assert.equal(summary(model('healthy', 'healthy', ['healthy', 'late_blight'])).suspected, true);
  assert.equal(summary(model('healthy')).suspected, false);
  for (const key of ['mirror_label', 'rotated_label']) {
    const result = {...model('healthy', 'unsure'), [key]: 'late_blight'};
    assert.equal(summary(result).suspected, true);
    assert.equal(summary(result).counts.unsure, 1);
  }
  assert.equal(summary(model('healthy', 'unsure', ['early_blight'])).counts.healthy, 0);
  assert.equal(summary({mode: 'quality', decision: {action: 'recapture'}}).suspected, false);
});
test('an outage pauses the queue and a retry keeps successful photos and original upload slots', async () => {
  const batch = new PhotoBatch(3);
  for (let i = 0; i < 3; i++) await batch.add(photo(i + '.jpg', i));
  const sent = [];
  const send = async file => {
    sent.push(file.name);
    if (sent.length === 2) throw new AnalysisInterrupted('Local model unavailable');
    return model('healthy');
  };
  await batch.analyze(send, () => {});
  assert.deepEqual(batch.items.map(i => i.state), ['done', 'interrupted', 'pending']);
  await batch.add(photo('extra.jpg', 3));
  assert.equal(batch.overLimit, 1);
  assert.equal(summarize(batch.items).failures, 1);
  await batch.analyze(send, () => {});
  assert.deepEqual(sent, ['0.jpg', '1.jpg', '1.jpg', '2.jpg']);
  assert.equal(summarize(batch.items).failures, 0);
  assert.equal(batch.remaining.length, 0);
  batch.clear();
});
test('CSV keeps canonical file, reference, failures and blank unscored cells, and escapes spreadsheet input', async () => {
  const batch = new PhotoBatch(1);
  await batch.add(new File(['wrong'], '=1+1.csv'));
  await batch.add(photo('a,"b"\nc.jpg'), {label: 'late_blight'});
  await batch.add(photo('duplicate.jpg'));
  await batch.add(photo('over.jpg', 2));
  await batch.analyze(async () => model('septoria', 'unsure'), () => {});
  const csv = batchCsv(batch, 'Same tomato crop');
  assert.match(csv, /"group","suspected_disease_flag","files_over_limit"/);
  assert.match(csv, /"model","plausible_labels"/);
  assert.match(csv, /"late_blight","","septoria"/);
  assert.match(csv, /"Same tomato crop","true","1","'=1\+1.csv"/);
  assert.match(csv, /"a,""b""\nc.jpg"/);
  assert.match(csv, /"failed","","","","","","Unsupported or damaged/);
  assert.match(csv, /"1","model","unsure","septoria","0.65","0.7","expert","Verify this photo.","late_blight"/);
  assert.ok(csv.endsWith('\r\n'));
  batch.clear();
});

test('unsure results show and export history for the original label, including zero support', async () => {
  const {fieldContext} = await import('../web/scanner.mjs');
  const batch = new PhotoBatch(1);
  await batch.add(photo('leaf.jpg'));
  const result = {...model('early_blight', 'unsure'), historical_field: {
    cohort_size: 38, predicted: 26, matched: 9, healthy_reference: 6, reference_total: 9
  }};
  await batch.analyze(async () => result, () => {});
  assert.match(fieldContext(result), /26 photos “Early blight”.*matched on 9.*6 had a healthy/);
  assert.match(batchCsv(batch, 'Same plant'), /"38","26","9","6","9"/);
  assert.equal(fieldContext(model('healthy')), '');
  assert.match(fieldContext({...model('healthy'), historical_field: {
    cohort_size: 38, predicted: 0, matched: 0, healthy_reference: 0, reference_total: 8
  }}), /never predicted “Healthy”.*8 photos/);
  batch.clear();
});

test('analyzing one specimen leaves other queued photos pending for batch analysis', async () => {
  const batch = new PhotoBatch(2);
  await batch.add(photo('own-photo.jpg', 1));
  await batch.add(photo('specimen.jpg', 2));
  const sent = [];
  const send = async file => { sent.push(file.name); return model('healthy'); };
  await batch.analyze(send, () => {}, batch.items[1].id);
  assert.deepEqual(sent, ['specimen.jpg']);
  assert.equal(batch.remaining[0].name, 'own-photo.jpg');
  await batch.analyze(send, () => {});
  assert.deepEqual(sent, ['specimen.jpg', 'own-photo.jpg']);
  batch.clear();
});

test('selecting a duplicate upload opens the same batch entry and an over-limit file has no entry', async () => {
  const batch = new PhotoBatch(1);
  const first = await batch.add(photo('leaf.jpg', 1));
  assert.equal(first, batch.items[0]);
  assert.equal(await batch.add(photo('same-leaf.jpg', 1)), first);
  assert.equal(await batch.add(photo('over-limit.jpg', 2)), undefined);
  assert.equal(first.duplicateCount, 1);
  batch.clear();
});
