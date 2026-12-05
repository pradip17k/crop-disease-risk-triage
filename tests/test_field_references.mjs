import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import {fieldReferences} from '../web/field-references.mjs';

const read = path => readFile(new URL('../' + path, import.meta.url));
test('25 distinct scanner references match the attributed historical field photos', async () => {
  const credits = JSON.parse(await read('web/samples/credits.json'));
  const archive = JSON.parse(await read('experiments/source-v2-historical-field/predictions.json'));
  const hashes = new Set();
  const counts = {};
  for (const photo of fieldReferences) {
    const credit = credits.find(row => row.key === photo.key);
    const hash = createHash('sha256').update(await read('web/' + photo.path)).digest('hex');
    assert.equal(photo.path, 'samples/' + credit.path);
    assert.equal(credit.sha256, hash);
    assert.equal(credit.license, 'CC BY 4.0');
    const record = archive.find(row => row.sha256 === hash);
    assert.equal(record.label, photo.label);
    assert.equal(record.source_url, credit.source);
    hashes.add(hash);
    counts[photo.label] = (counts[photo.label] ?? 0) + 1;
  }
  assert.equal(hashes.size, 25);
  assert.deepEqual(counts, {healthy:7, early_blight:6, late_blight:6, septoria:6});
});
