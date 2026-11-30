#!/usr/bin/env python3
"""Package one verified recording per RMSNorm variant."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import struct
import tarfile

REPO = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get('DEMO_ROOT', REPO / 'NPUSim_Prof_Live_Demo')).resolve()
BUILD = '20261125000323343'
RECORDED_ON = '2026-11-30'
NPUSIM_COMMIT = '7cac6a5770696dca026b4990728db13f5ecea7ce'
VARIANTS = ('0_naive', '1_preload_gamma', '2_multi_core', '3_vf',
            '4_double_buffer', '5_ub_utilization', '6_binary_sum')


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def validate_rep(data):
    magic, version, origin, head, count, entry, _, length = struct.unpack_from('<8sIHHIIIQ', data)
    assert (magic, version, origin, head, entry, length) == (
        b'npu-rep\0', 0x10000, 1, 36, 160, len(data))
    offset = head + count * entry
    names = set()
    for i in range(count):
        mark, name, kind, _, _, size, start = struct.unpack_from('<8s128sHHIQQ', data, head + i * entry)
        name = name.rstrip(b'\0')
        assert mark == magic and name not in names and start == offset and size > 0
        names.add(name)
        offset = start + size
        assert offset <= len(data)
        payload = data[start:offset]
        if kind == 1:
            validate_rep(payload)
        elif kind == 2:
            json.loads(payload)
        elif kind == 3:
            for line in payload.splitlines():
                if line.strip():
                    json.loads(line)
    assert offset == len(data)
    return names


def main():
    items = json.loads((ROOT / 'latest-measurements.json').read_text())
    by_name = {item['variant']: item for item in items}
    assert set(by_name) == {'rms_norm_quant_' + v for v in VARIANTS}
    selected = []
    logs = set()
    records = []
    for variant in VARIANTS:
        item = by_name['rms_norm_quant_' + variant]
        run = ROOT / item['run']
        assert run.name.startswith('npusim_' + RECORDED_ON.replace('-', '')), run
        assert item.get('precision_ok'), f'Precision not verified: {run}'
        log = ROOT / item['console_log']
        text = log.read_text()
        assert BUILD in text and 'Compare Difference length 0' in text, log
        assert 'Demo shape: a=128 r=256' in text, log
        assert 'RSS limit 12288 MiB, available memory reserve 1536 MiB' in text, log
        assert 'NPU SIM auto generate report succeeded!' in text, log
        databases = list((run / 'record').glob('*.db'))
        assert databases, f'Missing raw recording: {run}'
        stage = int(variant[0])
        expected_aiv = 1 if stage < 2 else 32
        for db in databases:
            with sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True) as conn:
                assert conn.execute('PRAGMA quick_check').fetchone() == ('ok',), db
                assert conn.execute(
                    "SELECT KernelInfoVal FROM KernelInfo WHERE KernelInfoAttr = 'helper_version'"
                ).fetchone() == ('0.8.0',), db
                assert conn.execute(
                    "SELECT KernelInfoVal FROM KernelInfo WHERE KernelInfoAttr = 'contract_version'"
                ).fetchone() == (7,), db
                active_aiv = conn.execute('''
                    SELECT COUNT(*) FROM (
                        SELECT DISTINCT ExecInstrCoreId, CoreTypeId
                        FROM ExecutedInstructions WHERE CoreTypeId IN (2, 3)
                    )
                ''').fetchone()[0]
                assert active_aiv == expected_aiv, (db, active_aiv, expected_aiv)
        reports = [ROOT / p for p in item['artifacts']['archives']]
        assert len(reports) == 1 and item['artifacts']['vf'] and item['artifacts']['traces'], run
        assert len(item['artifacts']['traces']) == (1 if stage < 2 else 16), run
        assert item['summaries'][0]['data']['kernel_info']['ai_core_active'] == expected_aiv, run
        for report in reports:
            entries = validate_rep(report.read_bytes())
            assert {b'SourceFiles.csv', b'SourceLines.csv', b'DebugInfo.csv'} <= entries, report
        selected.append(Path(item['run']))
        logs.add(Path(item['console_log']))
        records.append({
            'variant': item['variant'], 'run': item['run'],
            'console_log': item['console_log'], 'precision_ok': True,
            'launch_core_cap': expected_aiv,
            'report_core_selection': '0' if stage < 2 else 'all',
            'active_aiv': active_aiv,
            'kernel_info': item['summaries'][0]['data']['kernel_info'],
            'detections': item.get('detections', {}),
            'reports': [{'path': str(p.relative_to(ROOT)), 'sha256': digest(p)} for p in reports],
        })
    manifest = {'schema_version': 2, 'recorded_on': RECORDED_ON, 'cann_version': '9.3.0',
                'cann_build': BUILD, 'cann_internal_version': 'V100R001C13B076',
                'npusim_commit': NPUSIM_COMMIT, 'helper_version': '0.8.0', 'contract_version': 7,
                'device_compile_flags': ['-g', '--npu-arch=dav-3510', '-O3'],
                'shape': [128, 256], 'multi_core_launch_cap': 32,
                'report_core_selection': {'0-1': '0', '2-6': 'all'},
                'cpu_affinity_slots': 2, 'model_worker_threads': 2,
                'helper_register_delay_ms': 1000, 'collection': 'all',
                'report_features': ['scalar-ipc', 'vec-ipc', 'simd-perf', 'memory-utilization', 'vf-report-json'],
                'rss_limit_mib': 12288, 'memory_reserve_mib': 1536,
                'timeout_seconds': {str(stage): 3600 if stage < 2 else 900 for stage in range(7)},
                'runs': records}
    (ROOT / 'recording-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    # Publish only this suite in the measurement index. Old local runs stay on disk.
    (ROOT / 'measurements.json').write_text(json.dumps(
        [by_name['rms_norm_quant_' + v] for v in VARIANTS], indent=2, ensure_ascii=False) + '\n')

    output = REPO / 'NPUSim_Prof_Live_Demo.tar.gz'
    temporary = output.with_name(output.name + '.tmp')
    excluded = {'build', 'results', 'logs', 'acl-logs', '.cache', '.development'}

    def filter_entry(info):
        parts = Path(info.name).parts
        if any(p in {'.git', '__pycache__', '.pytest_cache'} for p in parts):
            return None
        if info.name.endswith(('.pyc', '.tmp')) or '.tmp.' in Path(info.name).name:
            return None
        return info

    with tarfile.open(temporary, 'w:gz', compresslevel=6) as archive:
        archive.add(ROOT, arcname=ROOT.name, recursive=False)
        for child in sorted(ROOT.iterdir()):
            if child.name in excluded or child.name.startswith('build.previous.'):
                continue
            archive.add(child, arcname=f'{ROOT.name}/{child.name}', filter=filter_entry)
        for run in selected:
            archive.add(ROOT / run, arcname=f'{ROOT.name}/{run}', filter=filter_entry)
        for log in sorted(logs | {Path('logs/build.log'), Path('logs/summary.log')}):
            if (ROOT / log).is_file():
                archive.add(ROOT / log, arcname=f'{ROOT.name}/{log}')
    with tarfile.open(temporary) as archive:
        names = archive.getnames()
        archived_runs = {str(Path(*Path(n).parts[1:4])) for n in names
                         if n.startswith(ROOT.name + '/results/')}
        assert archived_runs == {str(run) for run in selected}, archived_runs
        assert sum(n.endswith('.npu-rep') for n in names) == 7
    checksum = digest(temporary)
    temporary.replace(output)
    (REPO / (output.name + '.sha256')).write_text(checksum + '  ' + output.name + '\n')
    print(f'Packaged {len(records)} verified recordings: {output.stat().st_size:,} bytes')
    print('SHA-256:', checksum)


if __name__ == '__main__':
    main()
