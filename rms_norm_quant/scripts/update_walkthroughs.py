#!/usr/bin/env python3
"""Write bilingual presenter notes from the seven verified current recordings."""
import gzip
import json
import os
import sqlite3
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get('DEMO_ROOT', REPO / 'NPUSim_Prof_Live_Demo')).resolve()
DOWNLOAD_URL = ('https://media.githubusercontent.com/media/alexChurkin/'
                'NPUSim_PerfDemo_20261105/main/rms_norm_quant/NPUSim_Prof_Live_Demo.tar.gz')


def event_counts(item):
    path = ROOT / next(p for p in item['artifacts']['traces'] if '/core_0/' in p)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as stream:
        events = json.load(stream)['traceEvents']
    lanes = {e['pid']: e['args']['name'].split(' ')[0] for e in events
             if e.get('ph') == 'M' and e.get('name') == 'process_name'}
    counts = Counter()
    seen = set()
    for event in events:
        if event.get('ph') != 'X':
            continue
        instruction = event.get('args', {}).get('instr_id')
        if instruction is None:
            instruction = (event['ts'], event.get('dur'), event.get('args', {}).get('pc'))
        key = (event.get('pid'), event.get('name'), instruction)
        if key in seen:
            continue
        seen.add(key)
        counts[lanes.get(event.get('pid')), event.get('name')] += 1
    return counts


def core_profile(item):
    db, = (ROOT / item['run'] / 'record').glob('*.db')
    with sqlite3.connect(db.resolve().as_uri() + '?mode=ro&immutable=1', uri=True) as conn:
        dma = dict(conn.execute('''
            SELECT InstrTypeName, SUM(ProcessedBytes)
            FROM DmaMovProcessedBytes
            JOIN ExecutedInstructions USING (ExecInstrId)
            JOIN InstrTypes USING (InstrTypeId)
            WHERE ExecInstrCoreId = 0 AND CoreTypeId = 2
            GROUP BY InstrTypeName
        '''))
        pmu = dict(conn.execute('''
            SELECT SynthName, SynthValue
            FROM VfPMUSynthViewPerSubcore
            WHERE CoreId = 0 AND CoreTypeId = 2
              AND SynthName IN ('syn_c_ld_stall_membar', 'syn_c_vloop_stall')
        '''))
    return dma, pmu


def main():
    items = json.loads((ROOT / 'latest-measurements.json').read_text())
    by_stage = {int(i['variant'].split('_')[3]): i for i in items}
    assert set(by_stage) == set(range(7))
    assert all(Path(i['run']).name.startswith('npusim_20261130') and i['precision_ok'] for i in items)
    metrics = {s: i['summaries'][0]['data'] for s, i in by_stage.items()}
    counts = {s: event_counts(i) for s, i in by_stage.items()}
    profiles = {s: core_profile(i) for s, i in by_stage.items()}
    dma = {s: p[0] for s, p in profiles.items()}
    membar = {s: p[1]['syn_c_ld_stall_membar'] for s, p in profiles.items()}
    vloop = {s: p[1]['syn_c_vloop_stall'] for s, p in profiles.items()}
    clocks = {s: m['kernel_info']['kernel_total_clocks'] for s, m in metrics.items()}
    november_5_clocks = (112319, 111462, 8789, 8780, 7746, 7720, 7759)
    vf = {s: m['simd_vf_metrics']['vf_total_executions'] for s, m in metrics.items()}
    vf_per = {s: m['simd_vf_metrics']['vf_executions_per_core'] for s, m in metrics.items()}
    active = {s: m['kernel_info']['ai_core_active'] for s, m in metrics.items()}
    baseline_mte2 = metrics[0]['top_level_diagnosis']['dominant_pipeline_util']
    mte2_overlap = {s: metrics[s]['pipeline_overlap']['AIV0_MTE2_vs_AIV0_VEC'] for s in (3, 4, 5)}
    source = 'cann-samples/Samples/2_Performance/rms_norm_quant_story/src/'
    patterns = [('AIV0_MTE2', 'MOV_SRC_TO_DST_ALIGNv2'),
                ('AIV0_MTE3', 'MOV_SRC_TO_DST_ALIGNv2'), ('AIV0_PUSHQ', 'VF'),
                ('AIV0_PUSHQ', 'PUSH_PB'), ('AIV0_RVECLD', 'RV_VLD'),
                ('AIV0_RVECLD', 'RV_VLDI'), ('AIV0_RVECST', 'RV_VST'),
                ('AIV0_RVECST', 'RV_SMEM_BAR'), ('AIV0_RVECST', 'RV_SEND')]
    lane_table = ('| Lane / event | 0 | 1 | 2 | 3 | 4 | 5 | 6 |\n'
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n')
    for lane, event in patterns:
        lane_table += f'| {lane} / `{event}` | ' + ' | '.join(str(counts[s][lane, event]) for s in range(7)) + ' |\n'
    for base, extracted in ((REPO, False), (ROOT, True)):
        def source_link(filename):
            return f'[{filename}]({source}{filename})' if extracted else f'`{filename}`'

        access_en = '[Offline results](RESULTS.html)' if extracted else f'[Download the report archive]({DOWNLOAD_URL})'
        access_ru = '[Все результаты](RESULTS.html)' if extracted else f'[Скачать архив с отчётами]({DOWNLOAD_URL})'
        results = '[`RESULTS.html`](RESULTS.html)' if extracted else '`RESULTS.html`'
        manifest = '[`recording-manifest.json`](recording-manifest.json)' if extracted else '`recording-manifest.json`'
        enter_package = '' if extracted else 'cd NPUSim_Prof_Live_Demo\n'
        table = '| Variant | Nov 5 clocks | Nov 30 clocks | Active AIV | VF total | VF / AIV |'
        table += ' .npu-rep |\n' if extracted else '\n'
        table += '| --- | ---: | ---: | ---: | ---: | ---: |'
        table += ' --- |\n' if extracted else '\n'
        for s in range(7):
            i = by_stage[s]
            table += (f"| {i['variant'].removeprefix('rms_norm_quant_')} | {november_5_clocks[s]:,} | {clocks[s]:,} "
                      f"| {active[s]} | {vf[s]:,} | {vf_per[s]:g} |")
            table += f" [Open]({i['artifacts']['archives'][0]}) |\n" if extracted else '\n'
        diagnostics = '| Variant | Sync detector | Race detector |\n| --- | --- | --- |\n'
        for s in range(7):
            d = by_stage[s].get('detections', {})
            diagnostics += f"| {s} | {d.get('sync_instruction_detection', 'not recorded')} | {d.get('data_race_detection', 'not recorded')} |\n"
        pmu = '| Variant | VF PMU rows | SIMD sampling rows |\n| --- | ---: | ---: |\n'
        for s in range(7):
            rows = by_stage[s].get('collection_rows', {})
            pmu += f"| {s} | {rows.get('VfPMUMetrics', 0)} | {rows.get('SIMDSamplingStats', 0)} |\n"
        en = f'''# From repeated traffic to batched computation — new CANN recordings

[Русская версия](DEMO_STORY_RU.md) · [Setup](README.md) · {access_en}

**Full walkthrough: 0 → 1 → 2 → 3 → 4 → 5 → 6.** The short demo follows
0 → 1 → 2 → 5. These reports were recorded on
November 30, 2026 with CANN **9.3.0 / V100R001C13B076**, build **20261125000323343**,
and NPUSim **`7cac6a5`**. Each kernel was compiled with **`-g -O3`**.
The shape is **128 × 256**, the target is Ascend950/dav-3510, and all seven
numerical checks pass with absolute int8 tolerance 1.

Variants 0 and 1 intentionally launch and record one vector core. Variants 2–6
launch all **32 AIV lanes** and record with `--core-id all`. The database has
16 physical core IDs (0–7 and 16–23), each with AIV0 and AIV1. The report has 16 per-core trace
files and `ai_core_active=32`. The VF totals below span all active AIV lanes;
the timeline event table further down is explicitly for core 0 / AIV0.

{table}
The November 5 suite used the same shape and AIV scope on CANN build
`20261104000324968`. Kernel clocks measure simulated device execution.
Host recording and analysis are measured separately. Paths, hashes and settings are in
{manifest} inside the extracted package.

## Open the viewer before the presentation

Extract the archive and open {results} for links to all seven local `.npu-rep`
files. In the [web viewer](https://profiling-report.vercel.app/), select **en**
and import a file with **Open file…**. README also describes the VS Code extension.

The main view is **Timeline**. Use the **AIV0** groups from core 0, collapse the
SCALAR slot rows, and expand MTE2, MTE3, PUSHQ, RVECLD and RVECST for comparison.
Selecting an instruction opens **Details → Parameter**. Match instruction names
and source call sites; a PC belongs to a particular binary and can change after
recompilation. Count `VF` on `AIV0_PUSHQ`, not producer events on PUSHQ_DISPATCH.

In **Report statistics**, click **Performance analysis** at the top right.
Messages appear in the bottom panel's **Hint Message** column. `HintPassed=1`
means the rule ran. Source-line fields may be unspecified for kernel-level hints.
Small Grid counts physical IDs, so it can show 16 of 32 even for a full 32-AIV launch.

For memory coverage, expand **Memory load analysis → Memory topology**, choose
**UB**, and check the owner (AIV0 UB). The grid shows addresses touched by
recorded accesses; it does not measure live allocation or bandwidth saturation.
The viewer's other memory tabs do not imply those datasets were collected.

## 0 → 1: remove repeated gamma traffic

**Start with Unit utilization, then open Timeline and instruction details.**
AIV0 MTE2 is the most active pipeline in the baseline at **{baseline_mte2:.1%}**.
On core 0 / AIV0, the two
recurring MTE2 copies have distinct PCs and the same inlined `DataCopyPad`
implementation line. Use the order in `Process()` to identify
`CopyInGamma()` followed by `CopyInX()`. Gamma is shared across rows,
so move its load and conversion before the loop and look for a single
gamma copy in the version 1 trace.

The recorded AIV0 input transfers change from
**{counts[0]['AIV0_MTE2', 'MOV_SRC_TO_DST_ALIGNv2']} to {counts[1]['AIV0_MTE2', 'MOV_SRC_TO_DST_ALIGNv2']}**.
The sum of `ProcessedBytes` on MTE2 drops from **{dma[0]['MTE2']:,} to
{dma[1]['MTE2']:,} bytes**, while MTE3 stays at **{dma[1]['MTE3']:,} bytes**.
Kernel clocks change from **{clocks[0]:,} to {clocks[1]:,}**
({(1 - clocks[1] / clocks[0]) * 100:.1f}% reduction). The byte count measures
the saved traffic. Kernel Summary measures the speedup.

Sources {source_link('0_naive.asc')} and {source_link('1_preload_gamma.asc')}.

## 1 → 2: distribute rows across all vector cores

**Start with Kernel Summary, AI-core occupancy, and the Small Grid hint.**
Version 1 records one working AIV for 128 independent rows. The actionable
change is to split the rows across blocks. Version 2 gives each AIV four
contiguous rows using `GetBlockIdx()` and preloads gamma once per AIV. Check
`ai_core_active=32` in Kernel Summary and the occupancy of AIV0 and AIV1 on
each of the 16 physical IDs.

Recorded output transfers change from
**{counts[1]['AIV0_MTE3', 'MOV_SRC_TO_DST_ALIGNv2']} to {counts[2]['AIV0_MTE3', 'MOV_SRC_TO_DST_ALIGNv2']}**,
and VF executions per AIV from **{vf_per[1]:g} to {vf_per[2]:g}**. Kernel clocks change
from **{clocks[1]:,} to {clocks[2]:,}** ({clocks[1] / clocks[2]:.2f}×).
Use the per-core trace for event counts and the summary for whole-kernel totals.

Source {source_link('2_multi_core.asc')}.

## 2 → 3: group row-level operations into MicroAPI routines

Version 2 calls separate AscendC vector operators for casts, squaring,
reduction, normalization and quantization. Version 3 groups those operations
in two explicit SIMD routines per row. `ComputeRmsVf` reduces in registers and
writes one RMS value to UB. `ComputeNormQuantVf` broadcasts it and performs
normalization with gamma, scaling and int8 quantization. Row partitioning,
single buffering and the row-by-row DMA schedule carry over.

Compare PUSHQ and per-VF IPC. VF dispatches per AIV drop from **{vf_per[2]:g} to
{vf_per[3]:g}**. The compiled version shows one gamma conversion and one VF
dispatch for each of the four rows. Kernel Summary shows a slowdown from **{clocks[2]:,} to
{clocks[3]:,} clocks** (**{(clocks[3] / clocks[2] - 1):.1%} more**).
Source {source_link('3_vf.asc')}.

## 3 → 4: give input and output queues two buffers each

Increase `BUF_NUM` from 1 to 2 for the X and Y queues. While the VFs process
one row, the next input can be loaded into a spare X buffer and the previous
output can be written from the other Y buffer. The VF bodies and the number
and size of DMA transfers carry over.

Use Pipe Dependency to inspect waits for UB buffer release and compare the MTE2
and vector tracks. The low-overlap hint clears as reported AIV0 MTE2–vector
overlap rises from **{mte2_overlap[3]:.2%} to {mte2_overlap[4]:.2%}**.
Kernel clocks drop from **{clocks[3]:,} to {clocks[4]:,}**.
Source {source_link('4_double_buffer.asc')}.

## 4 → 5: batch whole rows in UB

Version 4 applies double buffering to individual rows. Version 5 sizes the
input, output and RMS buffers for a tile of rows. It computes the tile limit
from the UB budget, handles a partial last tile and moves the row loop inside
both VFs. In this recording, all four rows assigned to each AIV fit in one
batch with one X transfer and one Y transfer.

On core 0 / AIV0, Timeline shows **{counts[4]['AIV0_MTE2', 'MOV_SRC_TO_DST_ALIGNv2']} → {counts[5]['AIV0_MTE2', 'MOV_SRC_TO_DST_ALIGNv2']}** MTE2 copies, including gamma,
and **{counts[4]['AIV0_MTE3', 'MOV_SRC_TO_DST_ALIGNv2']} → {counts[5]['AIV0_MTE3', 'MOV_SRC_TO_DST_ALIGNv2']}** MTE3 copies. The DMA byte totals stay at
**{dma[5]['MTE2']:,} inbound and {dma[5]['MTE3']:,} outbound**. VF calls per
AIV fall from **{vf_per[4]:g} to {vf_per[5]:g}**. VF PMU top-down shows the
load-barrier stall fraction on this AIV falling from **{membar[4]:.1%} to
{membar[5]:.1%}** of optimal slots.

With one batch per AIV, the low-overlap hint returns at **{mte2_overlap[5]:.2%}**.
Kernel clocks still drop from **{clocks[4]:,} to {clocks[5]:,}**. The short
demo compares 2 → 5 to show the combined effect of MicroAPI, buffering and
batching (**{clocks[2]:,} → {clocks[5]:,} clocks**).
Source {source_link('5_ub_utilization.asc')}.

## 5 → 6: fold the reduction and precompute reciprocal RMS

Version 5 accumulates squares across vector chunks, computes RMS and divides
each input by it. Version 6 folds the squared chunks in pairs before
reducing. At width 256 the fold point is 128. A separate `ComputeRstdVf`
computes reciprocal RMS from the row sums. The final VF multiplies each input
by that reciprocal and applies gamma and int8 quantization.

DMA counts and bytes stay the same on core 0 / AIV0. VF calls per AIV increase
from **{vf_per[5]:g} to {vf_per[6]:g}**, and PMU vector-loop stalls on that AIV
rise from **{vloop[5]:.1%} to {vloop[6]:.1%}** of optimal slots. Kernel Summary
shows **{clocks[5]:,} → {clocks[6]:,} clocks** (**{(clocks[6] / clocks[5] - 1):.1%} more**)
for this shape. Source {source_link('6_binary_sum.asc')}.

## What the saved reports can show

Unit utilization and the architecture diagram help choose which pipe to open.
Instruction-cache events, per-instruction vector utilization and VF IPC help
inspect a specific VF. Match the same core, source location and work shape when
using them. For example, a reduction that stores a single result can have
low lane utilization by design.

These seven reports have no populated Roofline, Speed-of-Light, critical-path,
bubble, queue-full or UB bank-conflict results. SIMD sampling has raw rows
without per-address stall attribution in this export. The kernels run on SIMD,
so the Cube and SIMT analyses are outside this walkthrough.

## Measured timeline reference: core 0 / AIV0

These counts come directly from the core-0 Chrome traces, deduplicated by
instruction ID within a lane group. One DMA instruction can appear on multiple
slot tracks, so visible boxes are not necessarily distinct instructions.
DMA counts use `MOV_SRC_TO_DST_ALIGNv2`, excluding `MOV_SPR_XN` setup. `RV_VST` is one mnemonic;
the RVECST lane also contains barriers and end markers.

{lane_table}
Do not label arbitrary whitespace as a measured stall or infer that every
dependency disappeared. Check the actual overlap values and emitted hints in
each report. PMU/stall data availability is listed below; the old recordings'
absence of PMU data no longer describes this suite.

{pmu}
## Numerical checks and detectors

All seven output comparisons pass. Synchronization and race detectors answer
different questions, and their findings remain visible:

{diagnostics}
## Reproduce or regenerate

From the repository: `bash start.sh` builds and records all seven examples;
`bash start.sh 0 1 2 5` records the four presentation stops. From the extracted
package the same commands work. Python and NumPy are bundled; CANN and host
build tools must be installed. A physical NPU is unnecessary.

Single-core variants 0 and 1 have a one-hour timeout; the other variants default
to 15 minutes. `DEMO_TIMEOUT_SECONDS` overrides either limit. CPU affinity is
two slots; the RSS guard is 12 GiB with 1536 MiB of host memory kept available.

To regenerate report 5 from raw data without simulating again:

```bash
{enter_package}source demo/env.sh
RUN="$DEMO_ROOT/{by_stage[5]['run']}"
python3 -m npusim.main report -e "$RUN/record" -n all -o "$RUN/report-regenerated" \\
  --feature-list scalar-ipc,vec-ipc,simd-perf,memory-utilization,vf-report-json
```

`CANNSIM_COLLECT=all` selects categories, not cores. `REPORT_CORES` defaults to
`0` for variants 0–1 and `all` for 2–6; `RMS_DEMO_CORES=32` is the build-time
launch cap for multi-core variants.

## Historical viewer screenshots

The PNGs in [figures/demo](figures/demo/) are captures of the previous October 28
CANN multi-core suite. They illustrate the UI only; their timings, instruction
PCs, counts and hint lists are not evidence for the new recordings. The old raw
profiles are excluded from the current archive. For the current values, import
the November 30 `.npu-rep` files from {results} in the extracted package.
'''
        ru = f'''# От повторных передач к пакетным вычислениям — новый CANN

[English version](DEMO_STORY.md) · [Подготовка](README.md) · {access_ru}

**Полный сценарий: 0 → 1 → 2 → 3 → 4 → 5 → 6.** Для короткого показа
подойдёт маршрут 0 → 1 → 2 → 5. Отчёты записаны
30 ноября 2026 на CANN **9.3.0 / V100R001C13B076**, сборка **20261125000323343**,
и NPUSim **`7cac6a5`**. Все ядра собраны с **`-g -O3`**.
Форма — **128 × 256**, цель — Ascend950/dav-3510. Все семь численных проверок
пройдены с исходным допуском: абсолютная разница int8 не больше 1.

Варианты 0 и 1 намеренно запускают и записывают одно векторное ядро.
Варианты 2–6 запускают все **32 дорожки AIV** и записываются с `--core-id all`.
В базе 16 физических core ID (0–7 и 16–23), у каждого есть AIV0 и AIV1. В отчёте 16 трасс,
а `ai_core_active=32`. Суммы VF ниже относятся ко всем активным AIV;
таблица событий таймлайна ниже относится только к core 0 / AIV0.

{table}
В серии от 5 ноября использовались те же форма и число AIV на сборке
CANN `20261104000324968`. Такты измеряют выполнение в модели устройства.
Запись и анализ на хосте измеряются отдельно. Точные пути, настройки
и SHA-256 отчётов есть в {manifest} внутри распакованного комплекта.

## Перед выступлением: открыть просмотрщик

Распаковываем архив и открываем {results}. Там ссылки на все семь локальных
`.npu-rep`. В [веб-просмотрщике](https://profiling-report.vercel.app/) выбираем
**en** и импортируем нужный файл через **Open file…**. Установка расширения
VS Code описана в README.

На **Timeline** используем группы **AIV0** для core 0. Сворачиваем SCALAR slot,
раскрываем MTE2, MTE3, PUSHQ, RVECLD и RVECST. Выбор инструкции открывает
**Details → Parameter**. Сопоставляем имена инструкций и места вызова в исходнике;
PC относится к конкретному бинарнику и после пересборки может измениться.
Считаем `VF` на `AIV0_PUSHQ`, а не события производителя на PUSHQ_DISPATCH.

В правой панели **Report statistics** нажимаем **Performance analysis** сверху
справа. Сообщения появляются в нижней панели, в столбце **Hint Message**.
`HintPassed=1` означает, что правило выполнилось. Привязка хинта уровня ядра
к строке исходника может отсутствовать. Small Grid считает физические core ID
и может показать 16 из 32 при запуске всех 32 AIV.

Для памяти открываем **Memory load analysis → Memory topology → UB** и
проверяем владельца карты — AIV0 UB. Сетка показывает затронутые адреса;
она не измеряет живые выделения тензоров или насыщение пропускной способности.
Наличие других вкладок памяти в интерфейсе не подтверждает наличие их данных.

## 0 → 1: убрать повторную загрузку gamma

**Сначала Unit utilization, затем Timeline и параметры инструкций.** В
базовом варианте AIV0 MTE2 — самый активный конвейер (**{baseline_mte2:.1%}**).
На ядре 0 / AIV0 видны две
повторяющиеся передачи MTE2 с разными PC и одной строкой встроенной реализации
`DataCopyPad`. По порядку вызовов в `Process()` сопоставляем их с
`CopyInGamma()` и `CopyInX()`. Gamma общая для всех строк. Выносим её
загрузку и преобразование перед циклом и проверяем, что в трассе варианта 1
осталась одна передача gamma.

В записанном AIV0 число входных копирований меняется с
**{counts[0]['AIV0_MTE2', 'MOV_SRC_TO_DST_ALIGNv2']} на {counts[1]['AIV0_MTE2', 'MOV_SRC_TO_DST_ALIGNv2']}**.
Сумма `ProcessedBytes` на MTE2 падает с **{dma[0]['MTE2']:,} до
{dma[1]['MTE2']:,} байт**, а MTE3 передаёт **{dma[1]['MTE3']:,} байт** в обеих
версиях. По байтам виден объём сэкономленного трафика. Kernel Summary показывает
выигрыш для всего ядра **{clocks[0]:,} → {clocks[1]:,} тактов**
(**{(1 - clocks[1] / clocks[0]) * 100:.1f}%**).

Исходники {source_link('0_naive.asc')} и {source_link('1_preload_gamma.asc')}.

## 1 → 2: распределить строки по всем векторным ядрам

**Сначала Kernel Summary, AI-core occupancy и подсказка Small Grid.** В
варианте 1 один AIV обрабатывает 128 независимых строк. Следующий шаг —
распределить строки по блокам. Вариант 2 через `GetBlockIdx()` назначает
каждому AIV четыре соседние строки и один раз загружает gamma на каждом
AIV. Проверяем `ai_core_active=32`
в Summary и занятость AIV0 и AIV1 на каждом из 16 физических core ID.

Выходных копирований стало **{counts[2]['AIV0_MTE3', 'MOV_SRC_TO_DST_ALIGNv2']}
вместо {counts[1]['AIV0_MTE3', 'MOV_SRC_TO_DST_ALIGNv2']}**,
VF-вызовов на AIV — **{vf_per[2]:g} вместо {vf_per[1]:g}**.
Такты: **{clocks[1]:,} → {clocks[2]:,}** ({clocks[1] / clocks[2]:.2f}×).
Число событий смотрим по конкретной трассе, а сумму по всем ядрам — в сводке.

Исходник {source_link('2_multi_core.asc')}.

## 2 → 3: сгруппировать операции над строкой в MicroAPI-функции

Вариант 2 вызывает отдельные векторные операции AscendC для приведения типов,
квадрата, редукции, нормализации и квантования. В варианте 3 их группируют в
две явные SIMD-функции. `ComputeRmsVf` сводит сумму квадратов в регистрах и
записывает одно RMS на строку в UB. `ComputeNormQuantVf` размножает это
значение по вектору, применяет gamma и выполняет масштабирование и
квантование в int8. Разбиение по AIV, одинарные буферы и построчные DMA
сохраняются.

Сравниваем PUSHQ и VF IPC. Запусков VF на AIV становится **{vf_per[3]:g}
вместо {vf_per[2]:g}**. В трассе скомпилированного ядра видны один запуск
конвертации gamma и по одному запуску VF на каждую из четырёх строк.
Kernel Summary показывает замедление с
**{clocks[2]:,} до {clocks[3]:,} тактов** (**+{(clocks[3] / clocks[2] - 1):.1%}**).
Исходник {source_link('3_vf.asc')}.

## 3 → 4: выделить по два буфера для входа и выхода

`BUF_NUM` меняется с 1 на 2 для очередей X и Y. Пока VF обрабатывают одну
строку, следующий вход может загружаться в свободный буфер X, а предыдущий
выход записываться из второго буфера Y. Код VF, число и размер DMA-передач
сохраняются.

В Pipe Dependency смотрим ожидания освобождения UB-буферов и сопоставляем
дорожки MTE2 и векторных вычислений. Подсказка о низком перекрытии исчезает,
когда перекрытие на AIV0 растёт с **{mte2_overlap[3]:.2%} до
{mte2_overlap[4]:.2%}**. Такты падают с **{clocks[3]:,} до {clocks[4]:,}**.
Исходник {source_link('4_double_buffer.asc')}.

## 4 → 5: обрабатывать в UB пачку целых строк

Вариант 4 использует двойные буферы для отдельных строк. Вариант 5 выделяет
входной, выходной и RMS-буферы на пачку строк. Размер пачки рассчитывается по
бюджету UB, учитывается остаток последней пачки, а цикл по строкам
переносится внутрь обеих VF. В этом прогоне все четыре строки одного AIV
помещаются в одну пачку с одной передачей X и одной передачей Y.

На ядре 0 / AIV0 в Timeline видно **{counts[4]['AIV0_MTE2', 'MOV_SRC_TO_DST_ALIGNv2']} → {counts[5]['AIV0_MTE2', 'MOV_SRC_TO_DST_ALIGNv2']}** передач MTE2 с учётом gamma
и **{counts[4]['AIV0_MTE3', 'MOV_SRC_TO_DST_ALIGNv2']} → {counts[5]['AIV0_MTE3', 'MOV_SRC_TO_DST_ALIGNv2']}** передач MTE3. Объём DMA в обоих вариантах
составляет **{dma[5]['MTE2']:,} байт на входе и {dma[5]['MTE3']:,} на выходе**.
Вызовов VF на AIV становится **{vf_per[5]:g} вместо {vf_per[4]:g}**.
В VF PMU top-down доля простоев загрузок из-за барьеров на том же AIV
падает с **{membar[4]:.1%} до {membar[5]:.1%}** оптимальных слотов.

При одной пачке на AIV подсказка о низком перекрытии возвращается на
**{mte2_overlap[5]:.2%}**, а такты ядра падают с **{clocks[4]:,} до
{clocks[5]:,}**. Для короткого показа сравнение 2 → 5 даёт общий эффект
MicroAPI, буферизации и обработки пачкой (**{clocks[2]:,} → {clocks[5]:,} тактов**).
Исходник {source_link('5_ub_utilization.asc')}.

## 5 → 6: попарно сложить квадраты и заранее вычислить обратный RMS

Вариант 5 накапливает сумму квадратов по векторным порциям, вычисляет RMS
и делит на него каждый элемент. Вариант 6 попарно складывает квадраты из
двух частей строки перед редукцией. При ширине 256 точка разделения — 128.
Отдельная `ComputeRstdVf` вычисляет обратный RMS по суммам строк. Последняя
VF умножает элементы на обратный RMS, применяет gamma и квантует в int8.

Число и объём DMA на ядре 0 / AIV0 сохраняются. Вызовов VF на AIV становится
**{vf_per[6]:g} вместо {vf_per[5]:g}**, а доля простоев векторного цикла на
том же AIV растёт с **{vloop[5]:.1%} до {vloop[6]:.1%}** оптимальных слотов.
Для этой формы время ядра растёт с **{clocks[5]:,} до {clocks[6]:,} тактов**
(**+{(clocks[6] / clocks[5] - 1):.1%}**). Исходник {source_link('6_binary_sum.asc')}.

## Что видно в сохранённых отчётах

Unit utilization и Architecture diagram помогают решить, какую дорожку
открыть. I-cache events, Vector utilization и VF IPC полезны для разбора
конкретного VF. Сопоставляем ядро, участок исходника и объём работы. Например,
у записи одного результата редукции низкая загрузка векторных дорожек
соответствует самой операции.

В семи отчётах по нулю строк результатов Roofline, Speed-of-Light, Critical
Path, Bubble, Queue Full и UB Bank Conflicts. Для SIMD sampling есть сырые
счётчики. Привязка причин простоев к адресам в этой выгрузке пуста. Ядра
работают на SIMD, поэтому Cube и SIMT в сценарии не используются.

## Справочная таблица таймлайна: core 0 / AIV0

Числа посчитаны по Chrome traces для core 0 с удалением повторов по `instr_id`
внутри группы дорожек. Одна DMA-инструкция может отображаться на нескольких
слотах, поэтому число прямоугольников не обязательно равно числу инструкций.
Для DMA считаем `MOV_SRC_TO_DST_ALIGNv2`, исключая подготовку `MOV_SPR_XN`. `RV_VST` — отдельная
инструкция, а дорожка RVECST также содержит барьеры и маркеры завершения VF.

{lane_table}
Произвольный пустой участок не называем измеренным stall. Меньше событий не
доказывает исчезновение всех зависимостей. Проверяем значения перекрытия и
сообщения каждого отчёта. Наличие PMU и SIMD sampling в новых записях:

{pmu}
Прежнее описание об отсутствии PMU-данных к этой серии уже не относится.

## Проверка результата и детекторы

Все семь численных проверок пройдены. Детекторы синхронизации и гонок отвечают
на другие вопросы; их результаты сохранены:

{diagnostics}
## Повторный запуск

Из корня репозитория `bash start.sh` собирает и записывает все семь вариантов;
`bash start.sh 0 1 2 5` — четыре остановки сценария. Из распакованной демки
работают те же команды. Python и NumPy включены в пакет; CANN и инструменты
сборки должны быть установлены. Физический NPU не требуется.

Для однокорных 0 и 1 таймаут — час; для остальных — 15 минут.
`DEMO_TIMEOUT_SECONDS` переопределяет это значение. Affinity — два CPU,
RSS ограничен 12 ГиБ, резерв доступной памяти — 1536 МиБ.

Пересоздать отчёт 5 из записи без повторного расчёта:

```bash
{enter_package}source demo/env.sh
RUN="$DEMO_ROOT/{by_stage[5]['run']}"
python3 -m npusim.main report -e "$RUN/record" -n all -o "$RUN/report-regenerated" \\
  --feature-list scalar-ipc,vec-ipc,simd-perf,memory-utilization,vf-report-json
```

`CANNSIM_COLLECT=all` выбирает категории, а не ядра.
`REPORT_CORES` по умолчанию равен `0` для вариантов 0–1 и `all` для 2–6;
`RMS_DEMO_CORES=32` задаёт предел запуска при сборке многокорных вариантов.

## Исторические скриншоты просмотрщика

PNG в [figures/demo](figures/demo/) сняты с прежней серии на CANN от 28 октября
с многокорной записью. Они иллюстрируют интерфейс; их такты, PC, счётчики и списки
хинтов не подтверждают значения новой серии. Старые записи исключены из нового
архива. Для текущих значений открываем `.npu-rep` от 30 ноября через {results}.
'''
        (base / 'DEMO_STORY.md').write_text(en)
        (base / 'DEMO_STORY_RU.md').write_text(ru)
    offline_readme = (REPO / 'README.md').read_text()
    for filename in ('RESULTS.html', 'recording-manifest.json'):
        offline_readme = offline_readme.replace(f'`{filename}`', f'[`{filename}`]({filename})')
    (ROOT / 'README.md').write_text(offline_readme)
    print('Updated both walkthroughs in the repository and extracted package')


if __name__ == '__main__':
    main()
