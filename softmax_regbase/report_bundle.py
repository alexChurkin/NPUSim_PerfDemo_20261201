#!/usr/bin/env python3
"""Read finished Softmax recordings and optionally package the demo."""
import argparse
import hashlib
import html
from io import BytesIO
import json
from pathlib import Path
import re
import sqlite3
import tarfile

DEMO = Path(__file__).resolve().parent
BUNDLE = 'Softmax_RegBase_Reports'
SHAPE = (256, 2048)
ACTIVE_AIV = 32
VARIANTS = ('0_membase', '1_vf_fused', '2_binary_fold', '3_multi_row', '4_pipeline',
            '5_bigtile', '6_merged_vf', '7_merged_vf_direct')


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def read_run(work, variant):
    stage = int(variant[0])
    log = work / 'logs' / f'{variant}.record.log'
    if not log.is_file():
        return None
    text = log.read_text()
    if not all(marker in text for marker in (f'step {stage} PASSED', 'errors 0',
               'auto generate report succeeded', 'peak aggregate RSS')):
        return None
    run, = (work / 'results' / variant).glob('npusim_*')
    report, = run.glob('report/**/*.npu-rep')
    summary, = run.glob('report/**/summary.json')
    db, = (run / 'record').glob('*.db')
    vf, = run.glob('report/**/*vf_report.json')
    profile = json.loads(summary.read_text())
    with sqlite3.connect(db.resolve().as_uri() + '?mode=ro&immutable=1', uri=True) as conn:
        assert conn.execute('PRAGMA quick_check').fetchone() == ('ok',), db
        metadata = dict(conn.execute('SELECT KernelInfoAttr, KernelInfoVal FROM KernelInfo'))
        assert metadata['contract_version'] == 7 and metadata['helper_version'] == '0.8.0', db
        aiv = conn.execute('SELECT COUNT(*) FROM AiCoreOccupancy WHERE CoreTypeId IN (2, 3)').fetchone()[0]
        assert aiv == profile['kernel_info']['ai_core_active'] == ACTIVE_AIV, db
        assert metadata['exec_time_ticks'] == profile['kernel_info']['kernel_total_clocks'], db
        dma = conn.execute('''
            SELECT InstrTypeName, COUNT(*), SUM(ProcessedBytes)
            FROM DmaMovProcessedBytes JOIN ExecutedInstructions USING (ExecInstrId)
            JOIN InstrTypes USING (InstrTypeId)
            WHERE ExecInstrCoreId = 0 AND CoreTypeId = 2 AND InstrTypeName IN ('MTE2', 'MTE3')
            GROUP BY InstrTypeName
        ''').fetchall()
        pmu = dict(conn.execute('''
            SELECT SynthName, SynthValue FROM VfPMUSynthViewPerSubcore
            WHERE CoreId = 0 AND CoreTypeId = 2
             AND SynthName IN ('syn_c_ld_stall_membar', 'syn_c_vloop_stall')
        '''))
        rows = {table: conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
                for table in ('RooflinePoints', 'SpeedOfLightData', 'UBBankConflicts', 'SIMDStallsByAddr')}
    with report.open('rb') as stream:
        assert stream.read(8) == b'npu-rep\0', report
    info = {
        'case': variant,
        'report': f'reports/softmax_regbase_{variant}.npu-rep',
        'sha256': digest(report),
        'run': run.name,
        'cann_build': re.search(r'/(\d{17})/cann-9\.3\.0/', text)[1],
        'cann_samples_commit': (work / 'samples-commit.txt').read_text().strip(),
        'npusim_commit': (work / 'npusim-commit.txt').read_text().strip(),
        'kernel_clocks': profile['kernel_info']['kernel_total_clocks'],
        'active_aiv': aiv,
        'vf_total': profile['simd_vf_metrics']['vf_total_executions'],
        'core0_aiv0_dma': {name: {'count': count, 'bytes': size} for name, count, size in dma},
        'core0_aiv0_pmu': pmu,
        'aiv0_mte2_vector_overlap': profile['pipeline_overlap']['AIV0_MTE2_vs_AIV0_VEC'],
        'collection_rows': rows,
        'peak_rss_mib': int(re.search(r'peak aggregate RSS (\d+) MiB', text)[1]),
        'detectors': {key: (run / 'report' / f'{key}_report.txt').read_text().splitlines()[0]
                      for key in ('sync_instruction_detection', 'data_race_detection')},
    }
    return info, (work, run, log, report, summary, db, vf)


def package(records, manifest_path):
    output = DEMO / f'{BUNDLE}.tar.gz'
    temporary = output.with_name(output.name + '.tmp')
    rows = []
    for info, _ in records:
        name = html.escape(info['case'])
        href = html.escape(info['report'])
        rows.append(f'<tr><td>{name}</td><td>{info["kernel_clocks"]:,}</td>'
                    f'<td>{info["vf_total"]}</td><td><a href="{href}">.npu-rep</a></td></tr>')
    page = (
        '<!doctype html><meta charset="utf-8"><title>Softmax RegBase recordings</title>'
        '<style>body{font:16px/1.5 system-ui;max-width:62rem;margin:2rem auto}'
        'td,th{padding:.35rem .7rem;text-align:left;border-bottom:1px solid #ccc}</style>'
        f'<h1>Softmax RegBase · Ascend950 · {SHAPE[0]} × {SHAPE[1]}</h1>'
        '<p><a href="DEMO_STORY.md">English walkthrough</a> · '
        '<a href="DEMO_STORY_RU.md">Русский сценарий</a> · '
        '<a href="recording-manifest.json">Recording manifest</a></p>'
        '<table><thead><tr><th>Variant</th><th>Kernel clocks</th><th>VF total</th>'
        '<th>Viewer report</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table>'
    )

    def add(archive, path, name):
        archive.add(path, f'{BUNDLE}/{name}', filter=lambda member: None if
                    '__pycache__' in Path(member.name).parts else member)

    def add_text(archive, name, content):
        data = content.encode()
        member = tarfile.TarInfo(f'{BUNDLE}/{name}')
        member.size = len(data)
        archive.addfile(member, BytesIO(data))

    with tarfile.open(temporary, 'w:gz', compresslevel=3) as archive:
        add_text(archive, 'RESULTS.html', page)
        readme = (DEMO / 'README.md').read_text()
        add_text(archive, 'README.md',
                 readme.replace('`Softmax_RegBase_Reports/RESULTS.html`', '[`RESULTS.html`](RESULTS.html)'))
        add(archive, manifest_path, 'recording-manifest.json')
        for name in ('DEMO_STORY.md', 'DEMO_STORY_RU.md', 'membase-scalar-sync.patch', 'figures/full-shape'):
            add(archive, DEMO / name, name)
        source = records[0][1][0] / 'source'
        add(archive, source, 'source')
        for info, (work, run, log, report, summary, db, vf) in records:
            case = info['case']
            variant_source = work / 'source' / 'src' / f'{case}.asc'
            if not (source / 'src' / variant_source.name).is_file():
                add(archive, variant_source, f'source/src/{variant_source.name}')
            add(archive, report, info['report'])
            add(archive, db, f'records/{case}/{db.name}')
            add(archive, run / 'record' / '.soc-version', f'records/{case}/.soc-version')
            add(archive, run / 'record' / 'aicore_objects', f'records/{case}/aicore_objects')
            add(archive, summary, f'records/{case}/summary.json')
            add(archive, vf, f'records/{case}/{vf.name}')
            for trace in sorted(summary.parent.glob('core_*/trace_core*.json*')):
                add(archive, trace, f'records/{case}/{trace.parent.name}/{trace.name}')
            for detector in (run / 'report').glob('*_detection_report.txt'):
                add(archive, detector, f'records/{case}/{detector.name}')
            add(archive, log, f'logs/{log.name}')
            build_log = work / 'logs' / f'{case}.build.log'
            add(archive, build_log, f'logs/{build_log.name}')
    with tarfile.open(temporary) as archive:
        members = {member.name for member in archive}
    assert {name for name in members if name.endswith('.npu-rep')} == {
        f'{BUNDLE}/{info["report"]}' for info, _ in records
    }
    checksum = digest(temporary)
    temporary.replace(output)
    output.with_name(output.name + '.sha256').write_text(f'{checksum}  {output.name}\n')
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--package', action='store_true')
    args = parser.parse_args()
    records = {}
    for work in args.runs:
        for case in VARIANTS:
            if result := read_run(work.resolve(), case):
                records[case] = result
    ordered = [records[case] for case in VARIANTS if case in records]
    manifest = args.runs[0] / 'recording-manifest.json'
    manifest.write_text(json.dumps({'shape': SHAPE, 'runs': [info for info, _ in ordered]},
                                   indent=2, ensure_ascii=False) + '\n')
    print(manifest)
    if args.package:
        assert set(records) == set(VARIANTS), set(VARIANTS) - set(records)
        assert len({(info['cann_build'], info['npusim_commit'], info['cann_samples_commit'])
                    for info, _ in ordered}) == 1, 'Recordings use different toolchain revisions'
        package(ordered, manifest)


if __name__ == '__main__':
    main()
