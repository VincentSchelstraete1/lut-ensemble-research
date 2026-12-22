"""Run with: python3 -m unittest dashboard.tests.test_server"""
import contextlib
import hashlib
import http.client
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from dashboard.server import planner, runs
from dashboard.server.app import REPO, Handler, folders, main, sources
from dashboard.server.files import Reader, parse_lines
from dashboard.server.index import Library

NOW = 2_000_000_000


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))
    os.utime(path, (NOW, NOW))
    return path


def study_config(n=4, seed=1, epochs=4, smoke=False, **more):
    return dict(dict(family='NeuraLUT-XS', ensemble_size=n, seed=seed, epochs=epochs, period_epochs=2, smoke=smoke,
                     aggregation='sum', batch_size=1024, learning_rate=.001, protocol='v1', shared_input_layer=True,
                     shared_output_layer=True, hidden_layers=[4, 5], shared_output_bitwidth=3), **more)


def study_run(folder, accuracies=(50, 60, 60, 55), complete=True, sha='a' * 64, **config):
    c = study_config(**config)
    rows = [json.dumps(dict(epoch=i + 1, train_loss=2 - i / 10, seconds=10.0 * (i + 1), lr_start=.001, lr_end=.0009,
                            validation=dict(loss=1.0, accuracy=a - 1, tie_split_accuracy_pct=a, code_ties=3, n=100)))
            for i, a in enumerate(accuracies)]
    record = dict(config=c, status='running', data=dict(sha256='d'), active_rows=dict(
        train=dict(n=10, sha256='t'), checkpoint=dict(n=100, sha256='c'), explore=dict(n=5, sha256='e')),
        versions=dict(torch='1'), secret='x')
    if complete:
        record.update(status='complete', best_epoch=2, sha256=sha, cost=dict(wall_seconds=41.0, trainable_parameters=7),
                      checkpoint=dict(accuracy=59, loss=1.0, n=100, tie_split_accuracy_pct=60))
    write(folder / 'run.json', record)
    write(folder / 'epochs.jsonl', '\n'.join(rows) + '\n')


def lutens_run(folder, architecture='polylut', name='PolyLUT-XXS', **training):
    spec = dict(architecture=architecture, hidden_layers=[4, 5], shared_output_bitwidth=3)
    write(folder / 'run.json', dict(
        kind='lutens-run', status='complete', sha256='b' * 64, best_epoch=1,
        config=dict(name=name, layout='hybrid', seed=1, smoke=False, protocol='v2', specs=[spec] * 2, training=dict(
            dict(epochs=4, period_epochs=2, aggregation='sum', batch_size=1024, learning_rate=.001), **training)),
        dataset=dict(sha256='d'), rows=dict(train=dict(n=10, sha256='t'), checkpoint=dict(n=100, sha256='c')),
        checkpoint=dict(accuracy=70, loss=.9, n=100, tie_split_accuracy_pct=70), cost=dict(train_seconds=5.0),
        command=['lutens', 'train']))
    write(folder / 'epochs.jsonl', json.dumps(dict(epoch=1, train_loss=1, lr=.001, seconds=5.0, checkpoint=dict(
        loss=.9, accuracy=70, tie_split_accuracy_pct=70, code_ties=0, n=100))) + '\n')


def lutens_selection(folder, explore_role='explore', sha='b' * 64):
    m = dict(tie_split_accuracy_pct=70, accuracy_pct=69, loss=1.0, rows=512)
    pool = [dict(id=f'b:{i}', architecture='polylut', model='PolyLUT-XXS', index=i, seed=1) for i in range(2)]
    choices = [dict(selector='unpruned', keep=2, members=['b:0', 'b:1'], select_metrics=m, estimated_circuit_luts=9),
               dict(selector='random:seed=3', keep=1, members=['b:1'], select_metrics=dict(m, loss=1.5),
                    estimated_circuit_luts=None)]
    path = write(folder / 'selection.json', dict(
        kind='lutens-selection', smoke=False, combiner='sum', protocol='v2', pool=pool, member_luts=[4, None],
        runs=[dict(label='PolyLUT-XXS-n2-s1', sha256=sha)], choices=choices))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    write(folder / 'selection.sha256', digest + '\n')
    write(folder / 'exploration.json', dict(role=explore_role, selection_sha256=digest, results=[
        dict(metrics=dict(m, tie_split_accuracy_pct=68 - i)) for i in range(2)]))


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / 'lab' / 'runs'
        self.root.mkdir(parents=True)
        self.library = Library({'lab': self.root}, repo=self.root.parent)

    def index(self, now=NOW + 1):
        out = self.library.index(now)
        json.dumps(out, allow_nan=False)
        return out

    def run_record(self, **kw):
        return self.index(**kw)['runs'][0]


class Files(Case):
    def test_partial_last_line_is_normal_and_a_bad_middle_line_is_reported(self):
        self.assertEqual(parse_lines(b'{"epoch": 1}\n{"epo'), ([dict(epoch=1)], 0))
        self.assertEqual(parse_lines(b'{"epoch": 1}\nxx\n{"epoch": 2}\n'), ([dict(epoch=1), dict(epoch=2)], 1))
        self.assertEqual(parse_lines(b''), ([], 0))
        self.assertEqual(parse_lines(b'{"loss": NaN}\n'), ([dict(loss=None)], 0))

    def test_half_written_record_keeps_the_last_good_copy(self):
        path, reader = write(self.root / 'a/run.json', dict(x=1)), Reader()
        self.assertEqual(reader.json(path), dict(x=1))
        path.write_text('{"x": ')
        self.assertEqual(reader.json(path), dict(x=1))
        with self.assertRaisesRegex(ValueError, 'not readable yet'):
            Reader().json(path)

    def test_only_experiment_records_are_opened(self):
        for name in ('best.pt', 'indices.npz', 'explore-members.npz', 'jsc.h5', 'notes.json', 'train.log'):
            with self.assertRaises(PermissionError):
                Reader().json(write(self.root / name, 'x'))

    def test_nothing_is_written(self):
        study_run(self.root / 'study/xs4-1')
        lutens_selection(self.root / 'exp')

        def state():
            return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in self.root.rglob('*')}

        before = state()
        self.library.curves([self.index()['runs'][0]['id']])
        self.assertEqual(before, state())


class Runs(Case):
    def test_complete_study_run(self):
        study_run(self.root / 'study/xs4-1')
        r = self.run_record()
        self.assertEqual((r['id'], r['status'], r['model'], r['members'], r['architectures'], r['layout']),
                         ('lab~study~xs4-1', 'complete', 'NeuraLUT-XS', 4, ['neuralut'], 'hybrid'))
        self.assertEqual((r['best']['accuracy'], r['best']['epoch'], r['best']['final']), (60, 2, True))
        self.assertEqual((r['seconds'], r['parameters'], r['eta_seconds']), (41.0, 7, None))
        self.assertEqual([(c['stop'], c['best_epoch']) for c in r['cycles']], [(2, 2), (4, 2)])
        self.assertNotIn('secret', json.dumps(r))
        self.assertNotIn('explore', r['rows'])

    def test_running_stalled_and_just_started(self):
        study_run(self.root / 'study/xs4-1', accuracies=(50, 60, 58), complete=False)
        r = self.run_record()
        self.assertEqual((r['status'], r['epochs_done'], r['eta_seconds']), ('running', 3, 10))
        self.assertEqual((r['best']['epoch'], r['best']['final'], r['checkpoint_sha256']), (2, False, None))
        self.assertEqual(self.run_record(now=NOW + 1000)['status'], 'stalled')
        (self.root / 'study/xs4-1/epochs.jsonl').unlink()
        r = self.run_record()
        self.assertEqual((r['status'], r['best'], r['latest'], r['eta_seconds']), ('running', None, None, None))

    def test_unreadable_run_is_listed_and_does_not_break_others(self):
        study_run(self.root / 'study/xs4-1')
        write(self.root / 'study/xs4-2/run.json', '{"config"')
        self.assertEqual([r['status'] for r in self.index()['runs']], ['complete', 'unreadable'])

    def test_comparable_groups(self):
        study_run(self.root / 'a')
        lutens_run(self.root / 'b')
        study_run(self.root / 'c', epochs=300)
        study_run(self.root / 'd', smoke=True)
        study_run(self.root / 'e', aggregation='mean')
        study_run(self.root / 'f', seed=2, n=8)
        a, b, *others, f = [r['cohort'] for r in self.index()['runs']]
        self.assertEqual(a, b)   # both programs, other architecture, same data and budget
        self.assertEqual(a, f)
        self.assertEqual(len({a, *others}), 4)

    def test_fine_tuning_names_its_origin_and_forms_its_own_group(self):
        lutens_run(self.root / 'plain')
        lutens_run(self.root / 'tuned', name='PolyLUT-XXS 4 to 2 greedy +4 epochs lr 0.0003', period_epochs=4, learning_rate=.0003)
        path = self.root / 'tuned/run.json'
        record = json.loads(path.read_text())
        record['config']['start'] = dict(checkpoint_sha256='c' * 64, trained_members=4, trained_epochs=100, kept_members=[1, 3],
                                         selector='greedy', label='PolyLUT-XXS-n4-s1', run='/somewhere', secret='x')
        write(path, record)
        r = {r['folder']: r for r in self.index()['runs']}
        self.assertIsNone(r['plain']['start'])
        self.assertEqual((r['tuned']['start']['kept_members'], r['tuned']['start']['selector']), ([1, 3], 'greedy'))
        self.assertNotIn('secret', r['tuned']['start'])
        self.assertNotEqual(r['plain']['cohort'], r['tuned']['cohort'])

    def test_variant_separates_model_changes(self):
        study_run(self.root / 'a')
        study_run(self.root / 'b', shared_output_bitwidth=2)
        study_run(self.root / 'c', n=8, seed=5)
        a, b, c = [r['variant'] for r in self.index()['runs']]
        self.assertNotEqual(a, b)
        self.assertEqual(a, c)

    def test_first_maximum_wins(self):
        rows = [dict(epoch=i, val_accuracy=a) for i, a in enumerate((None, 3, 5, 5))]
        self.assertEqual(runs.best(rows)['epoch'], 2)
        self.assertIsNone(runs.best(rows[:1]))

    def test_plan(self):
        study_run(self.root / 'study/xs4-1')
        write(self.root / 'study/plan.json', [study_config(), study_config(seed=2)])
        write(self.root / 'unused/plan.json', [study_config(), study_config(seed=2)])
        out = self.index()
        self.assertEqual([[i['status'] for i in p['items']] for p in out['plans']],
                         [['complete', 'planned'], ['planned', 'planned']])
        self.assertEqual([p['started'] for p in out['plans']], [True, False])
        m = next(m for m in out['milestones'] if 'matrix' in m['title'])
        self.assertEqual((m['value'], m['total']), (1, 2))


class Pruning(Case):
    def test_lutens_experiment(self):
        lutens_run(self.root / 'pl')
        lutens_selection(self.root / 'exp')
        out = self.index()
        p, = out['pruning']
        self.assertEqual((p['runs'], p['explored'], p['problems']), (['lab~pl'], True, []))
        self.assertEqual([(r['selector'], r['seed'], r['members'], r['luts']) for r in p['results']],
                         [('unpruned', None, [0, 1], 9), ('random', 3, [1], None)])
        self.assertEqual([r['explore']['accuracy'] for r in p['results']], [68, 67])
        self.assertEqual([m['luts'] for m in p['pool']], [4, None])
        self.assertEqual(p['contribution'], [dict(member=0, solo=None, loss_without=.5),
                                             dict(member=1, solo=70, loss_without=None)])
        h, = out['hardware']   # an unknown cost creates no point
        self.assertEqual((h['luts'], h['dsps'], h['stage'], h['accuracy_role']), (9, None, 'estimated', 'explore'))

    def test_study_experiment(self):
        def m(a):
            return dict(tie_split_accuracy_pct=a, loss=2 - a / 100, accuracy_pct=a, macro_auc=.5)

        folder = self.root / 'study/xs2-1'
        study_run(folder, n=2)
        path = write(folder / 'selection.json', dict(
            checkpoint_sha256='a' * 64, smoke=False, role='pruning', metrics={'0': m(40), '1': m(50), '0,1': m(60)},
            paths={'greedy': [[1], [1, 0]], 'random-0': [[0], [0, 1]], 'exhaustive': [[0], [1], [0, 1]]}))
        write(folder / 'exploration.json', dict(
            role='explore', rows=dict(n=5), selection_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            metrics={'0': m(39), '1': m(49), '0,1': m(59)}))
        p, = self.index()['pruning']
        self.assertEqual([(r['selector'], r['keep'], r['explore']['accuracy']) for r in p['results']],
                         [('unpruned', 2, 59), ('greedy', 1, 49), ('random', 1, 39), ('every subset', 1, 39),
                          ('every subset', 1, 49), ('every subset', 2, 59)])
        self.assertEqual((p['labels'], p['pool'][0]['architecture']), (['NeuraLUT-XS-n2-s1'], 'neuralut'))
        self.assertEqual([c['solo'] for c in p['contribution']], [40, 50])
        self.assertAlmostEqual(p['contribution'][0]['loss_without'], .1)

    def test_protected_results_are_withheld(self):
        for role in ('final_test', 'reserve'):
            lutens_selection(self.root / role, explore_role=role)
        for p in self.index()['pruning']:
            self.assertTrue(p['withheld'])
            self.assertEqual(p['results'], [])
        self.assertEqual(self.index()['hardware'], [])

    def test_changed_selection_hides_explore_results(self):
        lutens_selection(self.root / 'exp')
        path = self.root / 'exp/selection.json'
        path.write_text(path.read_text().replace('"loss": 1.5', '"loss": 0.1'))
        p, = self.index()['pruning']
        self.assertFalse(p['explored'])
        self.assertEqual(len(p['problems']), 2)
        self.assertTrue(all(r['explore'] is None for r in p['results']))


class Hardware(Case):
    def test_reports_link_to_runs_and_keep_unknowns(self):
        study_run(self.root / 'study/xs4-1')
        lutens_run(self.root / 'pl')
        write(self.root / 'pl/hardware-placed.json', dict(stage='placed_and_routed', scope='circuit', source='Vivado',
                                                          luts=0, flip_flops=None))
        write(self.root / 'hardware/aaaaaaaaaaaa.json', dict(stage='estimated', scope='circuit', source='x', luts=5))
        write(self.root / 'hardware/other.json', dict(stage='guess', luts=5))
        a, b = sorted(self.index()['hardware'], key=lambda h: h['luts'])
        self.assertEqual((a['run'], a['luts'], a['flip_flops'], a['stage'], a['accuracy_role']),
                         ('lab~pl', 0, None, 'placed_and_routed', 'validation'))
        self.assertEqual((b['run'], b['accuracy'], b['brams']), ('lab~study~xs4-1', 60, None))

    def test_parts_and_pruned_circuits_do_not_borrow_the_run_accuracy(self):
        study_run(self.root / 'study/xs4-1')
        kept = lambda n: [dict(position=i, luts=1) for i in range(n)]
        for name, scope, members in (('whole', 'circuit', 4), ('pruned', 'circuit', 3), ('piece', 'component', 4)):
            write(self.root / f'study/xs4-1/hardware-{name}.json',
                  dict(stage='estimated', scope=scope, source='x', luts=5, members=kept(members)))
        got = {h['id'].split('-')[-1]: h for h in self.index()['hardware']}
        self.assertEqual({k: h['accuracy'] for k, h in got.items()}, dict(whole=60, pruned=None, piece=None))
        self.assertEqual(got['pruned']['members'], 3)
        self.assertIn('members 0+1+2 kept', got['pruned']['label'])
        self.assertIn('one part', got['piece']['label'])

    def exported(self, name, sha, kept, trained=2, luts=9, flip_flops=20, **run):
        """What `lutens export` leaves: circuit.json says which circuit, cost.json what it costs."""
        folder = self.root / 'rtl' / name
        write(folder / 'circuit.json', dict(
            kind='lutens-circuit', run=dict(sha256=sha, label='made elsewhere', **run), smoke=False, trained_members=trained,
            kept_members=kept, members=[dict(position=k, architecture='polylut') for k in kept]))
        write(folder / 'cost.json', dict(
            stage='estimated', scope='circuit', source='formula', luts=luts, flip_flops=flip_flops, latency_cycles=5,
            components=dict(neurons=luts - 2, combiner=2), component_flip_flops=dict(member_registers=flip_flops),
            members=[dict(position=k, architecture='polylut', luts=3, flip_flops=1) for k in kept], functionally_verified=True))
        return folder

    def imported(self, name, sha, kept, trained=2, **more):
        return write(self.root / f'hardware/{name}.json', dict(
            stage='placed_and_routed', scope='circuit', source='Vivado', luts=7, clock_period_ns=1.5, circuit=dict(
                checkpoint_sha256=sha, label='made elsewhere', kept_members=kept, trained_members=trained,
                architectures=['polylut'] * len(kept)), **more))

    def test_exported_circuits_show_their_parts_once(self):
        lutens_run(self.root / 'pl')
        lutens_selection(self.root / 'exp')     # its full ensemble costs 9 LUTs, the cost of member 1 is unknown
        self.exported('full', 'b' * 64, [0, 1])
        self.exported('again', 'b' * 64, [0, 1])
        self.exported('one', 'b' * 64, [1], luts=4)
        write(self.root / 'hardware' / ('b' * 12 + '.json'), dict(stage='estimated', scope='circuit', source='x', luts=9))
        out = self.index()
        self.assertEqual(out['problems'], [])
        got = sorted((h['accuracy_role'], h['members'], h['luts'], h['flip_flops'], h['accuracy'], len(h['components']))
                     for h in out['hardware'])
        self.assertEqual(got, [('explore', 1, 4, 20, 67, 2), ('explore', 2, 9, 20, 68, 2), ('validation', 2, 9, 20, 70, 2)])
        one = next(h for h in out['hardware'] if h['members'] == 1)
        self.assertEqual((one['chosen_by'], one['member_costs'][0]['position'], one['verified']), (['random'], 1, True))
        self.assertEqual(len({h['circuit_key'] for h in out['hardware']}), 2)

    def test_tool_results_get_the_accuracy_of_exactly_their_circuit(self):
        lutens_run(self.root / 'pl')
        lutens_selection(self.root / 'exp')
        self.imported('full', 'b' * 64, [0, 1])
        self.imported('one', 'b' * 64, [1])
        self.imported('other', 'b' * 64, [0])
        self.imported('b' * 12 + '-stranger', 'c' * 64, [0, 1])    # the content counts, not the file name
        got = {h['id'].split('~')[-1]: h for h in self.index()['hardware'] if h['stage'] == 'placed_and_routed'}
        self.assertEqual({k: (h['accuracy'], h['accuracy_role']) for k, h in got.items()}, {
            'full': (70, 'validation'), 'one': (67, 'explore'), 'other': (None, None), 'b' * 12 + '-stranger': (None, None)})
        self.assertEqual((got['one']['experiment'], got['one']['run']), ('lab~exp', 'lab~pl'))
        self.assertIn('members 1 kept · 1.5 ns target', got['one']['label'])
        self.assertIsNone(got['b' * 12 + '-stranger']['run'])

    def test_archived_and_broken_circuits(self):
        self.exported('archived', 'e' * 64, [0], trained=1, archived=True)
        (self.exported('broken', 'f' * 64, [0]) / 'circuit.json').write_text('{"kind": "lutens-circuit"}')
        out = self.index()
        h, = out['hardware']
        self.assertEqual((h['origin'], h['label'], h['accuracy']), ('reference', 'made elsewhere, our circuit', None))
        self.assertEqual(len(out['problems']), 1)

    def test_the_archived_vivado_result_is_shown(self):
        out = Library({'lab': self.root}).index(NOW)
        got = {h['stage']: (h['luts'], h['flip_flops'], h['circuit_key']) for h in out['hardware']}
        self.assertEqual(got, dict(placed_and_routed=(244, 270, '892310cee021|0'), synthesized=(245, 270, '892310cee021|0')))


def analysis(folder, role='select', sha='b' * 64, **more):
    write(folder / 'analysis.json', dict(
        kind='lutens-analysis', role=role, smoke=False, protocol='v2', rows=dict(n=512, sha256='s'), classes=['g'], members=[{}, {}],
        pairs={}, ensemble={}, member_luts=None, estimated_circuit_luts=None, commit='c', secret='x',
        pool=[dict(id=f'b:{i}', architecture='polylut', model='PolyLUT-XXS', index=i, seed=1) for i in range(2)],
        runs=[dict(label='PolyLUT-XXS-n2-s1', sha256=sha, path='/x')]) | more)


class Analyses(Case):
    def test_shape(self):
        analysis(self.root / 'one')
        a = self.index()['analyses'][0]
        self.assertEqual((a['rows'], a['checkpoints'], a['pool'][1]['luts'], a['provenance']), (512, ['b' * 64], None, dict(commit='c')))

    def test_other_rows_are_never_shown(self):
        for role in ('explore', 'reserve', 'final_test', None):
            analysis(self.root / 'one', role=role, ensemble=dict(accuracy=12.345))
            out = self.index()
            self.assertEqual((out['analyses'], len(out['problems'])), ([], 1))
            self.assertNotIn('12.345', json.dumps(out))


class SeedComparisons(Case):
    def test_sizes_use_one_run_per_seed_and_one_budget(self):
        for seed, gain in ((1, 4), (2, 5), (3, 6)):
            study_run(self.root / f'a/xs1-{seed}', accuracies=[60] * 4, n=1, seed=seed, sha=f'{seed}1')
            study_run(self.root / f'a/xs4-{seed}', accuracies=[60] * 4, n=4, seed=seed, sha=f'{seed}4')
            path = self.root / f'a/xs4-{seed}/run.json'
            record = json.loads(path.read_text())
            record['checkpoint']['tie_split_accuracy_pct'] = 60 + gain
            write(path, record)
        study_run(self.root / 'a/repeat', n=1, seed=1, sha='r')
        study_run(self.root / 'a/active', n=4, seed=4, complete=False)
        study_run(self.root / 'b/xs4-1', n=4, seed=1, epochs=8, sha='z')
        sizes = [s for s in self.index()['seeds']['sizes'].values() if s['comparisons']]
        self.assertEqual(len(sizes), 1)
        c = sizes[0]['comparisons'][0]
        self.assertEqual((c['members'], c['against'], c['n'], c['mean'], c['p'], c['reading']), (4, 1, 3, 5, .25, 'exploratory'))

    def test_pruning_joins_an_experiment_with_its_run(self):
        lutens_run(self.root / 'run')
        lutens_selection(self.root / 'e')
        out = self.index()
        group = out['pruning'][0]['seed_group']
        c = out['seeds']['pruning']['comparisons']
        self.assertEqual([(x['group'], x['method'], x['against'], x['reading']) for x in c], [])   # random is a control, not a strategy
        self.assertEqual({(s['group'], s['method']) for s in out['seeds']['pruning']['summaries']}, {(group, 'unpruned'), (group, 'random')})

    def test_protected_and_unexplored_experiments_stay_out(self):
        lutens_run(self.root / 'run')
        lutens_selection(self.root / 'e', explore_role='final_test')
        self.assertEqual(self.index()['seeds']['pruning']['summaries'], [])


@unittest.skipIf(planner.plan is None, 'PyYAML is missing')
class Plans(Case):
    TEXT = 'out: runs/p\nconfigs: [configs/polylut/xxs.yml]\nmembers: [2]\nseeds: [1, 2, 3]\nepochs: 4\n'

    def setUp(self):
        super().setUp()
        repo = self.root.parent
        write(repo / 'configs/polylut/xxs.yml', 'name: PolyLUT-XXS\narchitecture: polylut\n')
        write(repo / 'plans/p.yml', self.TEXT + 'hypothesis: "a: b"\n')

    def items(self):
        out = self.index()
        self.assertEqual(out['problems'], [])
        return {i['seed']: i for i in out['planner'][0]['items']}

    def test_states(self):
        # In its own folder, an equal run elsewhere, and nothing.
        lutens_run(self.root / 'p/polylut-xxs-n2-s1')
        lutens_run(self.root / 'elsewhere')
        path = self.root / 'elsewhere/run.json'
        record = json.loads(path.read_text())
        record['config'].update(seed=2, protocol='jsc-cernbox-v2')
        write(path, record)
        i = self.items()
        self.assertEqual([(i[s]['status'], i[s]['elsewhere']) for s in (1, 2, 3)], [('complete', None), ('planned', 'complete'), ('planned', None)])
        self.assertEqual(i[1]['next'].split()[:2], ['lutens', 'analyze'])
        self.assertEqual(i[1]['steps'], dict(analyzed=False, selected=False, explored=False))
        self.assertIsNone(i[3]['next'])
        for part in ('--config configs/polylut/xxs.yml', '--members 2', '--seed 3', '--epochs 4', '--out runs/p/polylut-xxs-n2-s3'):
            self.assertIn(part, i[3]['command'])
        # Another budget or another dataset is another run.
        for change in (dict(protocol='jsc-v3'), dict(training=dict(record['config']['training'], epochs=5))):
            write(path, dict(record, config=dict(record['config'], **change)))
            self.assertIsNone(self.items()[2]['elsewhere'])

    def test_steps_and_blocked(self):
        lutens_run(self.root / 'p/polylut-xxs-n2-s1')
        analysis(self.root / 'an')
        lutens_selection(self.root / 'e')
        i = self.items()[1]
        self.assertEqual((i['steps'], i['next']), (dict(analyzed=True, selected=True, explored=True), None))
        lutens_run(self.root / 'p/polylut-xxs-n2-s2')   # it holds seed 1
        self.assertEqual(self.items()[2]['status'], 'blocked')

    def test_a_stopped_run_is_resumed(self):
        lutens_run(self.root / 'p/polylut-xxs-n2-s1')
        path = self.root / 'p/polylut-xxs-n2-s1/run.json'
        write(path, dict(json.loads(path.read_text()), status='failed', error='interrupted'))
        self.assertEqual(self.items()[1]['next'], f'lutens resume {path.parent}')

    def test_a_broken_plan_is_reported_and_the_others_stay(self):
        for text in ('- a', 'out: [', self.TEXT + 'typo: 1\n', self.TEXT.replace('epochs: 4\n', '')):
            write(self.root.parent / 'plans/bad.yml', text)
            out = self.index()
            self.assertEqual(([p['id'] for p in out['planner']], len(out['problems'])), (['p'], 1), text)

    def test_the_page_writes_plans_that_can_be_read(self):
        p = planner.plan.read(REPO / 'dashboard/tests/draft.yml')
        self.assertEqual((p['question'], p['hypothesis']), ('Is it: yes or no? # "really"', "- it's\n  two lines: é"))
        self.assertEqual(len(planner.plan.runs(p)), 12)


class Web(Case):
    def setUp(self):
        super().setUp()
        study_run(self.root / 'study/xs4-1')
        pages = self.root.parent / 'dist'
        write(pages / 'index.html', '<html>app</html>')
        write(self.root.parent / 'private.txt', 'private')
        handler = type('H', (Handler,), dict(library=self.library, pages=pages))
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def ask(self, path, method='GET', **headers):
        c = http.client.HTTPConnection('127.0.0.1', self.server.server_port)
        self.addCleanup(c.close)
        c.request(method, path, headers=headers)
        r = c.getresponse()
        return r, r.read()

    def test_api(self):
        r, body = self.ask('/api/index')
        self.assertEqual((r.status, len(json.loads(body)['runs'])), (200, 1))
        r, body = self.ask('/api/curves?id=lab~study~xs4-1&id=lab~..~..&id=nope')
        self.assertEqual({k: len(v) for k, v in json.loads(body).items()}, {'lab~study~xs4-1': 4})
        tag = r.getheader('ETag')
        self.assertEqual(self.ask('/api/curves?id=lab~study~xs4-1', **{'If-None-Match': tag})[0].status, 304)
        self.assertEqual(self.ask('/api/other')[0].status, 404)

    def test_read_only_and_local(self):
        for method in ('POST', 'PUT', 'DELETE', 'PATCH'):
            self.assertEqual(self.ask('/api/index', method)[0].status, 501)
        self.assertEqual(self.ask('/api/index', Host='evil.example')[0].status, 403)

    def test_pages(self):
        for path in ('/', '/experiments/x', '/../private.txt', '/%2e%2e/private.txt'):
            r, body = self.ask(path)
            self.assertEqual((r.status, body), (200, b'<html>app</html>'))

    def test_source_names(self):
        self.assertEqual(list(sources(['/a/x/runs', '/b/x/runs', '/c/y'])), ['x', 'x-2', 'y'])


class Command(Case):
    def setUp(self):
        super().setUp()
        self.pages = self.root.parent / 'dist'
        write(self.pages / 'index.html', '<html>app</html>')

    def start(self, *args, pages=None):
        """Run the command until it would wait for requests, then press Ctrl+C."""
        out = io.StringIO()
        with mock.patch.multiple(Handler, pages=pages or self.pages, library=None), \
                mock.patch('webbrowser.open') as browser, contextlib.redirect_stdout(out), \
                mock.patch.object(ThreadingHTTPServer, 'serve_forever', side_effect=KeyboardInterrupt) as serve:
            try:
                main(['--port', '0', '--runs', str(self.root), *args])
                stopped = None
            except SystemExit as e:
                stopped = str(e)
        return out.getvalue(), browser, serve, stopped

    def test_opens_the_browser_at_the_real_port_unless_told_not_to(self):
        out, browser, serve, _ = self.start()
        browser.assert_called_once()
        self.assertRegex(browser.call_args.args[0], r'^http://localhost:[1-9]\d+$')
        self.assertIn(browser.call_args.args[0], out)
        out, browser, serve, _ = self.start('--no-open')
        browser.assert_not_called()
        serve.assert_called_once()

    def test_explains_how_to_build_the_pages(self):
        _, browser, serve, message = self.start(pages=self.root / 'none')
        self.assertIn('not built yet', message)
        self.assertRegex(message, r'npm --prefix \S*/dashboard/web ci\n +npm --prefix \S*/dashboard/web run build')
        browser.assert_not_called()
        serve.assert_not_called()

    def test_busy_port(self):
        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as other:
            _, browser, serve, message = self.start('--port', str(other.server_port))
        self.assertIn(f'--port {other.server_port + 1}', message)
        browser.assert_not_called()

    def test_folders(self):
        repo = self.root.parent
        with mock.patch.dict(os.environ):
            os.environ.pop('LUTENS_DASHBOARD_RUNS', None)
            self.assertEqual(folders(repo=repo), [repo / 'runs'])
            write(repo / 'dashboard/folders.txt', '# comment\n\n/a/runs\nruns\n')
            self.assertEqual(folders(repo=repo), [Path('/a/runs'), repo / 'runs'])
            os.environ['LUTENS_DASHBOARD_RUNS'] = os.pathsep.join(('/b', '/c'))
            self.assertEqual(folders(repo=repo), ['/b', '/c'])
            self.assertEqual(folders(['/d'], repo), ['/d'])

    def test_real_process_serves_locally_and_stops_on_ctrl_c(self):
        study_run(self.root / 'study/xs4-1')
        before = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in self.root.rglob('*')}
        # A shell makes background jobs ignore Ctrl+C. The first line undoes that if the tests run in one.
        code = ('import signal, sys; signal.signal(signal.SIGINT, signal.default_int_handler); '
                'from pathlib import Path; from dashboard.server.app import Handler, main; '
                'Handler.pages = Path(sys.argv[1]); main(sys.argv[2:])')
        p = subprocess.Popen([sys.executable, '-c', code, str(self.pages), '--no-open', '--port', '0', '--runs', str(self.root)],
                             cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(p.kill)
        self.assertIn('reading  lab:', p.stdout.readline())
        port = int(p.stdout.readline().split('localhost:')[1].split()[0])
        c = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        self.addCleanup(c.close)
        c.request('GET', '/api/index')
        self.assertEqual(len(json.loads(c.getresponse().read())['runs']), 1)
        p.send_signal(signal.SIGINT)   # with a browser connection still open
        out, err = p.communicate(timeout=10)
        self.assertEqual((p.returncode, out.strip(), err), (0, 'Dashboard stopped.', ''))
        self.assertEqual(before, {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in self.root.rglob('*')})


if __name__ == '__main__':
    unittest.main()
