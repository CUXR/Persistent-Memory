/* global __dirname */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');
const ts = require('typescript');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');

function loadModule(relativePath, requireModule = require, globals = {}) {
  const code = ts.transpileModule(fs.readFileSync(path.join(__dirname, '..', relativePath), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.React, esModuleInterop: true },
  }).outputText;
  const context = { exports: {}, require: requireModule, ...globals };
  vm.runInNewContext(code, context, { filename: relativePath });
  return context.exports;
}

function fixture() {
  let scenario = 'normal';
  const delays = [];
  const fixtureModule = loadModule('data/fixtures.ts', require, {
    // Exercise the scenario logic without waiting for artificial network latency.
    setTimeout: (callback, delay) => { delays.push(delay); return setTimeout(callback, 0); },
  });
  return {
    source: fixtureModule.createFixtureDataSource(() => scenario),
    fixtureModule,
    delays,
    scenario: next => { scenario = next; },
  };
}

async function allPages(load) {
  const items = [];
  let cursor;
  const cursors = new Set();
  do {
    const page = await load(cursor);
    items.push(...page.items);
    cursor = page.nextCursor;
    if (cursor) { assert.ok(!cursors.has(cursor), 'Pagination must advance'); cursors.add(cursor); }
  } while (cursor);
  assert.equal(new Set(items.map(item => item.id)).size, items.length, 'Pages must not repeat records');
  return items;
}

test('history pages stay ordered, searchable, and distinguish recordings from saved episodes', async () => {
  const { source } = fixture();
  const history = await allPages(cursor => source.listHistory({ cursor }));
  assert.ok(history.length > 15);
  assert.ok(history.every((item, i) => i === 0 || history[i - 1].startTime >= item.startTime));
  assert.equal(new Set(history.filter(item => item.kind === 'recording').map(item => item.status)).size, 4);
  const episode = history.find(item => item.kind === 'episode');
  assert.ok((await source.getEpisode(episode.id)).transcript.length);
  const recording = history.find(item => item.kind === 'recording' && item.status === 'processing');
  const detail = await source.getRecording(recording.id);
  const results = await allPages(cursor => source.listHistory({ query: detail.transcript[0].text, cursor }));
  assert.ok(results.some(item => item.id === recording.id));
});

test('people/facts paginate and unnamed-person rename propagates without changing identity', async () => {
  const { source } = fixture();
  const people = await allPages(cursor => source.listPeople({ cursor }));
  assert.ok(people.length > 10);
  const unnamed = (await source.listPeople({ unnamedOnly: true })).items;
  assert.ok(unnamed.length && unnamed.every(person => person.isUnnamed));
  const facts = await allPages(cursor => source.listFacts(people[0].id, { cursor }));
  assert.ok(facts.length > 8);
  const hobbies = await allPages(cursor => source.listFacts(people[0].id, { category: 'hobby', cursor }));
  assert.ok(hobbies.length && hobbies.every(fact => fact.category === 'hobby'));
  const id = unnamed[0].id;
  const renamed = await source.renamePerson(id, { firstName: 'Review', lastName: 'Partner' });
  assert.equal(renamed.id, id);
  assert.equal(renamed.isUnnamed, false);
  assert.equal((await source.getPerson(id)).displayName, 'Review Partner');
  assert.ok((await source.listPeople({ query: 'Review Partner' })).items.some(person => person.id === id));
  assert.ok(!(await source.listPeople({ unnamedOnly: true })).items.some(person => person.id === id));
  const history = await allPages(cursor => source.listHistory({ cursor }));
  assert.ok(history.filter(item => item.person?.id === id).every(item => item.person.displayName === 'Review Partner'));
});

test('fact editing updates conversation facts; deletion retains facts without a dangling link', async () => {
  const { source } = fixture();
  const person = (await source.listPeople({})).items[0];
  const fact = (await source.listFacts(person.id, {})).items.find(item => item.sourceEpisodeId);
  assert.ok(fact);
  await source.updateFact(person.id, fact.id, { text: '  Corrected fact  ', category: 'hobby' });
  assert.equal((await source.getEpisode(fact.sourceEpisodeId)).learnedFacts.find(item => item.id === fact.id).text, 'Corrected fact');
  await assert.rejects(source.updateFact(person.id, fact.id, { text: '  ', category: null }), /required/);
  await assert.rejects(source.updateFact('wrong-person', fact.id, { text: 'Invalid', category: null }), /no longer exists/);
  const before = (await source.getPerson(person.id)).episodeCount;
  await source.deleteEpisode(fact.sourceEpisodeId);
  await assert.rejects(source.getEpisode(fact.sourceEpisodeId), /no longer exists/);
  const retained = (await source.listFacts(person.id, {})).items.find(item => item.id === fact.id);
  assert.equal(retained.text, 'Corrected fact');
  assert.equal(retained.sourceEpisodeId, undefined);
  assert.equal((await source.getPerson(person.id)).episodeCount, before - 1);
});

test('empty, server error, slow loading and failed-save fixtures remain reviewable', async () => {
  const f = fixture();
  const person = (await f.source.listPeople({})).items[0];
  f.scenario('saveFails');
  await assert.rejects(f.source.renamePerson(person.id, { firstName: 'Should', lastName: 'Fail' }), /couldn't save/);
  assert.equal((await f.source.getPerson(person.id)).displayName, person.displayName);
  f.scenario('empty');
  assert.equal((await f.source.listPeople({})).items.length, 0);
  assert.equal((await f.source.listHistory({})).items.length, 0);
  f.scenario('error');
  await assert.rejects(f.source.listPeople({}), /reach the server/);
  f.scenario('slow');
  await f.source.listHistory({});
  assert.ok(f.delays.at(-1) >= 2500);
});

test('unidentified provisional partners do not invent person IDs or speaker identities', async () => {
  const f = fixture();
  f.scenario('unidentified');
  const recording = (await f.source.listHistory({})).items.find(item => item.kind === 'recording' && item.status === 'processing');
  assert.ok(recording);
  assert.equal(recording.person, undefined);
  const detail = await f.source.getRecording(recording.id);
  assert.equal(detail.person, undefined);
  assert.ok(detail.transcript.some(turn => turn.speaker === 'unknown'));
  assert.ok(detail.transcript.filter(turn => turn.speaker === 'unknown').every(turn => !turn.personId && turn.speakerLabel === 'Unknown speaker'));
});

test('a supplied data source can render through the shared provider with no fixture controls', () => {
  const f = fixture();
  const context = loadModule('data/DataSourceContext.tsx', name => name === './fixtures' ? f.fixtureModule : require(name));
  function Probe() {
    const value = context.useDataSource();
    assert.equal(value.source, f.source);
    assert.equal(value.fixtures, undefined);
    assert.equal(typeof value.invalidate, 'function');
    return React.createElement('span', null, 'injected source');
  }
  const html = renderToStaticMarkup(React.createElement(context.DataSourceProvider, { source: f.source }, React.createElement(Probe)));
  assert.ok(html.includes('injected source'));
});
