"""Checkpointed, read-only full-quota dry run for E1 generation."""
from collections import Counter
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

from . import pipeline as p
from .full_generation import plan, source_identity
from .inputs import E0Reader
from .run import e0_bundle

SCHEMA = 'e1-full-quota-dry-run-v1'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.pending-' + os.urandom(12).hex())
    with temp.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _rss_bytes():
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except Exception:
        return None


class PeakRSS:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        while not self._stop.wait(self.interval):
            value = _rss_bytes()
            if value is not None:
                self.peak = max(self.peak, value)

    def __enter__(self):
        value = _rss_bytes()
        if value is not None:
            self.peak = value
        self._thread = threading.Thread(target=self._sample, name='e1-dry-run-rss', daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        value = _rss_bytes()
        if value is not None:
            self.peak = max(self.peak, value)


def _keys(cfg):
    return list(plan(cfg, 1))


def make_identity(cfg, identity, chunk_size):
    keys = _keys(cfg)
    return {
        'schema': SCHEMA,
        'source_identity': identity,
        'source_identity_sha256': p.digest(p.canonical_json(identity)),
        'config_sha256': p.digest(p.canonical_json(cfg)),
        'plan_sha256': sha_bytes(canonical(keys)),
        'requested': len(keys),
        'chunk_size': chunk_size,
        'mode': 'read-only-generator-no-png-manifest-or-journal',
        'test_pixels_read': False,
    }


def _chunk_name(index):
    return f'chunk-{index:05d}.json'


def _write_chunk(root, payload):
    raw = canonical(payload)
    checksum = sha_bytes(raw)
    name = _chunk_name(payload['chunk_index'])
    atomic(root / name, raw)
    atomic(root / (name + '.sha256'), f'{checksum}  {name}\n'.encode('ascii'))


def _read_chunk(root, index, expected_identity, expected_start, expected_stop, keys=None, cfg=None):
    name = _chunk_name(index)
    path = root / name
    sidecar = root / (name + '.sha256')
    raw = path.read_bytes()
    expected_line = f'{sha_bytes(raw)}  {name}\n'.encode('ascii')
    if sidecar.read_bytes() != expected_line:
        raise ValueError(f'Dry-run chunk checksum mismatch: {name}')
    value = json.loads(raw)
    if (value.get('schema') != SCHEMA or value.get('identity_sha256') != expected_identity
            or value.get('start') != expected_start or value.get('stop') != expected_stop
            or value.get('completed') is not True):
        raise ValueError(f'Dry-run chunk identity/bounds/incomplete: {name}')
    if len(value.get('records', [])) != expected_stop - expected_start:
        raise ValueError(f'Dry-run chunk sample coverage mismatch: {name}')
    positions = [item.get('position') for item in value['records']]
    if positions != list(range(expected_start, expected_stop)):
        raise ValueError(f'Dry-run chunk positions are not contiguous: {name}')
    if keys is not None and cfg is not None:
        for record in value['records']:
            class_id, class_index = keys[record['position']]
            labels = list(p.CLASS_TO_LABELS[class_id])
            target = None if len(labels) == 1 else cfg['overlap_bins'][class_index % 4]
            if (record.get('sample_id') != f'e1-train-{class_id:02}-{class_index:06}'
                    or record.get('class_id') != class_id or record.get('labels') != labels
                    or record.get('target_bin') != target or type(record.get('accepted')) is not bool
                    or type(record.get('attempts')) is not int or record['attempts'] < 1
                    or not isinstance(record.get('rejection_gates'), dict)):
                raise ValueError(f'Dry-run record does not match locked plan: {name}')
    return value


def _record(position, row, statistic, keys, cfg):
    class_id, class_index = keys[position]
    labels = list(p.CLASS_TO_LABELS[class_id])
    sample_id = f'e1-train-{class_id:02}-{class_index:06}'
    target_bin = None if len(labels) == 1 else cfg['overlap_bins'][class_index % 4]
    accepted = row is not None and statistic.get('accepted') is True
    fallback = statistic.get('placement_fallback') or {}
    raw_rejections = fallback.get('pre_fallback_rejected', statistic.get('rejected', {}))
    record = {
        'position': position,
        'sample_id': sample_id,
        'class_id': class_id,
        'labels': labels,
        'target_bin': target_bin,
        'accepted': accepted,
        'attempts': statistic.get('attempts'),
        'rejection_gates': statistic.get('rejected', {}),
        'pre_fallback_rejection_gates': raw_rejections,
        'fallback_policy': fallback.get('policy'),
        'candidate_attempt': fallback.get('candidate_attempt'),
        'exhaustion_attempt': fallback.get('exhaustion_attempt'),
        'fallback_recovered_gate': fallback.get('recovered_gate'),
        'fallback_candidates_examined': len(fallback.get('candidates_examined', [])),
        'fallback_v2_candidates_examined': len(statistic.get('fallback_v2_candidates_examined', [])),
        'seconds': statistic.get('seconds'),
    }
    if accepted:
        record['actual_overlap_bin'] = row['overlap_bin']
        record['png_sha256'] = row['png_sha256']
    else:
        record['diagnostics'] = statistic.get('fallback_v2_candidates_examined', [])
    return record


def _aggregate(root, identity, cfg, keys, chunk_size, chunk_count, peak_rss):
    classes = Counter()
    targets = Counter()
    actual = Counter()
    gates = Counter()
    fallback = Counter()
    fallback_gates = Counter()
    class_pass = Counter()
    class_blocked = Counter()
    target_pass = Counter()
    target_blocked = Counter()
    raw_gates = Counter()
    blocked = []
    accepted = 0
    records_seen = 0
    total_seconds = 0.0
    for index in range(chunk_count):
        start = index * chunk_size
        stop = min(start + chunk_size, len(keys))
        chunk = _read_chunk(root, index, identity, start, stop, keys, cfg)
        total_seconds += chunk['elapsed_seconds']
        chunk_peak = chunk.get('peak_rss_sampled_bytes')
        if chunk_peak is not None:
            peak_rss = max(peak_rss or 0, chunk_peak)
        for record in chunk['records']:
            records_seen += 1
            classes[str(record['class_id']) + '/' + ''.join(map(str, record['labels']))] += 1
            targets[record['target_bin'] or 'single'] += 1
            gates.update(record['rejection_gates'])
            raw_gates.update(record['pre_fallback_rejection_gates'])
            if record['accepted']:
                accepted += 1
                class_pass[str(record['class_id']) + '/' + ''.join(map(str, record['labels']))] += 1
                target_pass[record['target_bin'] or 'single'] += 1
                actual[record['actual_overlap_bin'] or 'single'] += 1
            else:
                class_blocked[str(record['class_id']) + '/' + ''.join(map(str, record['labels']))] += 1
                target_blocked[record['target_bin'] or 'single'] += 1
                blocked.append({k: record[k] for k in ('sample_id', 'class_id', 'labels', 'target_bin',
                                                        'attempts', 'rejection_gates', 'diagnostics')})
            if record['fallback_policy']:
                fallback[record['fallback_policy']] += 1
                fallback_gates[record['fallback_recovered_gate'] or 'unspecified'] += 1
    return {
        'schema': SCHEMA + '-summary',
        'identity_sha256': identity,
        'config_sha256': p.digest(p.canonical_json(cfg)),
        'requested': len(keys),
        'checked': records_seen,
        'pass': accepted,
        'blocked_count': len(blocked),
        'blocked': blocked,
        'class_counts': dict(classes),
        'class_pass_counts': dict(class_pass),
        'class_blocked_counts': dict(class_blocked),
        'target_bin_counts': dict(targets),
        'target_bin_pass_counts': dict(target_pass),
        'target_bin_blocked_counts': dict(target_blocked),
        'actual_bin_counts': dict(actual),
        'rejection_gate_counts': dict(gates),
        'pre_fallback_rejection_gate_counts': dict(raw_gates),
        'fallback_counts': dict(fallback),
        'fallback_recovered_gate_counts': dict(fallback_gates),
        'wall_seconds_generation_chunks': total_seconds,
        'peak_rss_bytes_sampled': peak_rss,
        'peak_rss_mib_sampled': peak_rss / (1024 * 1024) if peak_rss is not None else None,
        'complete': records_seen == len(keys) and not blocked,
        'status': 'PASS' if records_seen == len(keys) and not blocked else 'BLOCKED',
        'training': 'NOT RUN',
        'dataset_writes': 0,
        'test_pixels_read': False,
    }


def run_chunks(sources, cfg, source_id, output, *, chunk_size=4096, resume=False,
               max_new_chunks=None, rss_monitor=None):
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('chunk_size must be a positive integer')
    if max_new_chunks is not None and (type(max_new_chunks) is not int or max_new_chunks < 1):
        raise ValueError('max_new_chunks must be positive')
    root = Path(output)
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
        (root / 'chunks').mkdir()
    if not root.is_dir() or not (root / 'chunks').is_dir():
        raise ValueError('Missing dry-run checkpoint directory')
    identity_obj = make_identity(cfg, source_id, chunk_size)
    identity_sha = sha_bytes(canonical(identity_obj))
    keys = _keys(cfg)
    identity_path = root / 'identity.json'
    if resume:
        saved = json.loads(identity_path.read_text(encoding='utf-8'))
        if saved != identity_obj:
            raise ValueError('Dry-run source/config/input identity changed; refusing checkpoint reuse')
    else:
        atomic(identity_path, canonical(identity_obj))
        atomic(root / 'identity.sha256', (identity_sha + '  identity.json\n').encode('ascii'))
        atomic(root / 'state.json', canonical({'status': 'READY', 'checked': 0, 'requested': identity_obj['requested']}))

    sidecar_expected = f'{identity_sha}  identity.json\n'.encode('ascii')
    if (root / 'identity.sha256').read_bytes() != sidecar_expected:
        raise ValueError('Dry-run identity checksum mismatch')
    requested = identity_obj['requested']
    chunk_count = (requested + chunk_size - 1) // chunk_size
    chunk_dir = root / 'chunks'
    known = {'identity.json', 'identity.sha256', 'state.json', 'summary.json', 'summary.sha256', 'chunks', '.dry-run.lock'}
    if any(item.name not in known for item in root.iterdir()):
        raise ValueError('Unexpected dry-run evidence file')
    lock_path = root / '.dry-run.lock'
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError('Dry-run checkpoint is locked; verify the owner/process before removing lock') from error
    os.close(fd)
    try:
        complete = set()
        for index in range(chunk_count):
            start = index * chunk_size
            stop = min(start + chunk_size, requested)
            data_path = chunk_dir / _chunk_name(index)
            hash_path = chunk_dir / (_chunk_name(index) + '.sha256')
            if data_path.exists() != hash_path.exists():
                raise ValueError(f'Incomplete chunk publication: {index}')
            if data_path.exists():
                _read_chunk(chunk_dir, index, identity_sha, start, stop, keys, cfg)
                complete.add(index)
        extras = {item.name for item in chunk_dir.iterdir()} - {
            name for index in complete for name in (_chunk_name(index), _chunk_name(index) + '.sha256')
        }
        if extras:
            raise ValueError('Unrecognized/incomplete chunk evidence: ' + ','.join(sorted(extras)))

        started_all = time.perf_counter()
        new_chunks = 0
        for index in range(chunk_count):
            if index in complete:
                continue
            start = index * chunk_size
            stop = min(start + chunk_size, requested)
            records = []
            callback_positions = []
            chunk_started = time.perf_counter()

            def sink(position, row, image, statistic):
                callback_positions.append(position)
                records.append(_record(position, row, statistic, keys, cfg))
                # Do not retain generated pixels, rows, or images after recording their hashes.
                del image, row

            rows, images, report = p.generate(sources, cfg, divisor=1, start=start, stop=stop,
                                               on_sample=sink, collect=False)
            del rows, images
            expected_positions = list(range(start, stop))
            if callback_positions != expected_positions or len(records) != stop - start:
                raise ValueError(f'Chunk callback coverage incomplete: {index}')
            if report.get('requested') != stop - start or report.get('produced', 0) + len(report.get('failures', [])) != stop - start:
                raise ValueError(f'Generator did not account for every sample in chunk {index}')
            payload = {
                'schema': SCHEMA,
                'identity_sha256': identity_sha,
                'chunk_index': index,
                'start': start,
                'stop': stop,
                'completed': True,
                'status': 'BLOCKED' if report.get('failures') else 'PASS',
                'elapsed_seconds': time.perf_counter() - chunk_started,
                'peak_rss_sampled_bytes': rss_monitor.peak if rss_monitor is not None else _rss_bytes(),
                'records': records,
            }
            _write_chunk(chunk_dir, payload)
            complete.add(index)
            new_chunks += 1
            print(json.dumps({'event': 'chunk_complete', 'chunk_index': index, 'start': start,
                              'stop': stop, 'status': payload['status'],
                              'elapsed_seconds': payload['elapsed_seconds'],
                              'completed_chunks': len(complete), 'chunk_count': chunk_count},
                             sort_keys=True), flush=True)
            atomic(root / 'state.json', canonical({'status': 'RUNNING', 'checked': sum(
                min(chunk_size, requested - i * chunk_size) for i in complete), 'requested': requested,
                'completed_chunks': sorted(complete), 'identity_sha256': identity_sha}))
            if max_new_chunks is not None and new_chunks >= max_new_chunks:
                break

        checked = sum(min(chunk_size, requested - i * chunk_size) for i in complete)
        peak = rss_monitor.peak if rss_monitor is not None else _rss_bytes()
        if len(complete) != chunk_count:
            state = {'status': 'INCOMPLETE', 'checked': checked, 'requested': requested,
                     'identity_sha256': identity_sha, 'invocation_seconds': time.perf_counter() - started_all}
            atomic(root / 'state.json', canonical(state))
            return state
        summary = _aggregate(chunk_dir, identity_sha, cfg, keys, chunk_size, chunk_count, peak)
        summary['invocation_seconds_this_run'] = time.perf_counter() - started_all
        summary['chunk_count'] = chunk_count
        summary['chunk_size'] = chunk_size
        summary['verified_chunks'] = sorted(complete)
        raw = canonical(summary)
        summary_sha = sha_bytes(raw)
        atomic(root / 'summary.json', raw)
        atomic(root / 'summary.sha256', (summary_sha + '  summary.json\n').encode('ascii'))
        atomic(root / 'state.json', canonical({'status': summary['status'], 'checked': requested,
            'requested': requested, 'identity_sha256': identity_sha, 'summary_sha256': summary_sha,
            'blocked_count': summary['blocked_count']}))
        return summary
    except BaseException as error:
        atomic(root / 'state.json', canonical({'status': 'INTERRUPTED', 'identity_sha256': identity_sha,
            'error_type': type(error).__name__, 'error': str(error)[:1000]}))
        raise
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mnist-root', type=Path, required=True)
    parser.add_argument('--e0-input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--chunk-size', type=int, default=4096)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-new-chunks', type=int)
    args = parser.parse_args()
    cfg = json.loads(Path(__file__).with_name('config.json').read_text(encoding='utf-8'))
    output = args.output.resolve()
    for source in (args.mnist_root.resolve(), args.e0_input.resolve()):
        if output == source or output.is_relative_to(source):
            raise ValueError('Dry-run evidence must be outside input/dataset roots')
    monitor = PeakRSS()
    with monitor:
        with E0Reader(args.e0_input) as store:
            registry, _, _ = e0_bundle(store)
            sources = {item.id: item for item in p.load_mnist_train(args.mnist_root, registry)}
            identity = source_identity(cfg, args.mnist_root, store.provenance)
        result = run_chunks(sources, cfg, identity, args.output, chunk_size=args.chunk_size,
                            resume=args.resume, max_new_chunks=args.max_new_chunks, rss_monitor=monitor)
        result['peak_rss_mib_sampled'] = monitor.peak / (1024 * 1024) if monitor.peak else None
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
