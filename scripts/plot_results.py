"""Plot raw-recomputed results; first run python -m scripts.analyze_results."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/analysis/resnet18-cpu-json-v1'
LABELS = {
    'fastapi_no_batch': 'FastAPI',
    'bentoml_no_batch': 'BentoML без пакетирования',
    'triton_no_batch': 'Triton без пакетирования',
    'bentoml_batch': 'BentoML с пакетированием',
    'triton_batch': 'Triton с пакетированием',
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit = json.loads((OUT/'audit.json').read_text(encoding='utf-8'))
    if audit['failures'] or audit['checked_runs'] != 90:
        raise ValueError('Raw-data audit did not pass; run scripts.analyze_results first')
    groups = defaultdict(list)
    records = json.loads((OUT/'recomputed_runs.json').read_text(encoding='utf-8'))
    for record in records:
        summary = record['summary']
        assert summary['validity']['passed'], record['source']
        groups[(summary['configuration'], summary['offered_rps'])].append(summary)
    assert len(groups) == 30 and all(len(v) == 3 for v in groups.values())
    rows = []
    for (config, rate), runs in sorted(groups.items()):
        row = dict(configuration=config, rate_rps=rate, repetitions=len(runs),
                   slo_passes=sum(r['slo']['passed'] for r in runs))
        metrics = {
            'p95_ms': [r['request_latency']['p95_ms'] for r in runs],
            'p50_ms': [r['request_latency']['p50_ms'] for r in runs],
            'success_rps': [r['completion_throughput_rps'] for r in runs],
            'cohort_success_rps': [r['cohort_success_rps'] for r in runs],
            'failure_percent': [100*r['failure_fraction'] for r in runs],
            'cpu_percent': [r['resources']['service']['mean_cpu_percent_of_quota'] for r in runs],
            'memory_mib': [r['resources']['service']['mean_memory_bytes']/2**20 for r in runs],
            'peak_cpu_percent': [r['resources']['service']['peak_cpu_percent_of_quota'] for r in runs],
            'peak_memory_mib': [r['resources']['service']['peak_memory_bytes']/2**20 for r in runs],
        }
        for name, values in metrics.items():
            row[name] = median(values)
            row[name+'_min'] = min(values)
            row[name+'_max'] = max(values)
        rows.append(row)
    with (OUT/'summary.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT/'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    colors = ['#d1495b', '#1976a3', '#2b9348', '#9254a1', '#ec9b23']
    markers = ['o', 's', '^', 'D', 'v']

    def lines(ax, metric):
        for (config, label), color, marker in zip(LABELS.items(), colors, markers):
            data = sorted((r for r in rows if r['configuration'] == config), key=lambda r: r['rate_rps'])
            x = [r['rate_rps'] for r in data]
            y = [r[metric] for r in data]
            ax.plot(x, y, color=color, marker=marker, label=label, linewidth=2, markersize=5)
            ax.fill_between(x, [r[metric+'_min'] for r in data],
                            [r[metric+'_max'] for r in data], color=color, alpha=.12)
        ax.set_xticks([4, 8, 17, 24, 33, 41])
        ax.set_xlabel('Предлагаемая нагрузка, запросов/с')
        ax.grid(alpha=.2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax in axes:
        lines(ax, 'p95_ms')
        ax.axhline(200, color='#555555', linestyle='--', linewidth=1)
        ax.set_ylabel('p95 успешных HTTP-запросов, мс')
    axes[0].set_title('Задержка в рабочем диапазоне')
    axes[0].set_ylim(0, 220)
    axes[1].set_title('Полный диапазон, включая перегрузку')
    axes[1].set_ylim(bottom=0)
    axes[1].text(5, 225, 'Порог: 200 мс', color='#555555', fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False)
    fig.suptitle('ResNet18 на CPU — задержка HTTP', fontsize=16)
    fig.text(.5, .135, 'Медиана трёх повторов; заливка — минимум–максимум. FastAPI при 41 запросе/с выходит за левую шкалу.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .16, 1, .94))
    fig.savefig(OUT/'latency.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    lines(axes[0], 'success_rps')
    axes[0].plot([4, 41], [4, 41], '--', color='#666666', linewidth=1)
    axes[0].set_title('Успешно обработанные запросы')
    axes[0].set_ylabel('Успешные ответы внутри окна, запросов/с')
    lines(axes[1], 'failure_percent')
    axes[1].axhline(1, linestyle='--', color='#666666', linewidth=1)
    axes[1].set_title('Доля неуспешных запросов')
    axes[1].set_ylabel('Ошибки и тайм-ауты, %')
    axes[1].set_ylim(bottom=-.5)
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False)
    fig.suptitle('ResNet18 на CPU — пропускная способность и ошибки', fontsize=16)
    fig.text(.5, .135, 'Медиана трёх повторов; заливка — минимум–максимум. Пунктир: полная обработка нагрузки / порог ошибок 1%.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .16, 1, .94))
    fig.savefig(OUT/'throughput_errors.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, metric, title, ylabel in zip(axes.flat,
            ['cpu_percent', 'memory_mib', 'peak_cpu_percent', 'peak_memory_mib'],
            ['Средняя загрузка CPU', 'Среднее потребление памяти', 'Пиковая загрузка CPU', 'Пиковое потребление памяти'],
            ['CPU, % от квоты 4 CPU', 'Память контейнера, МиБ', 'CPU, % от квоты 4 CPU', 'Память контейнера, МиБ']):
        lines(ax, metric)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    for ax in axes[:, 0]:
        ax.axhline(100, color='#666666', linestyle='--', linewidth=1)
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False)
    fig.suptitle('ResNet18 на CPU — ресурсы сервиса', fontsize=16)
    fig.text(.5, .085, 'Медиана трёх повторов; заливка — минимум–максимум. cgroup v2; RAM — memory.current. Лимит памяти: 4 ГиБ.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .1, 1, .96))
    fig.savefig(OUT/'resources.png', dpi=170)
    plt.close(fig)

    batch_rows = json.loads((OUT/'batches.json').read_text(encoding='utf-8'))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for config, color, marker in [('bentoml_batch', colors[3], 'D'), ('triton_batch', colors[4], 'v')]:
        data = sorted((r for r in batch_rows if r['configuration'] == config), key=lambda r:r['rate_rps'])
        for ax, metric in zip(axes, ['mean_batch', 'multi_execution_percent']):
            ax.plot([r['rate_rps'] for r in data], [r[metric] for r in data], marker=marker,
                    color=color, label=LABELS[config], linewidth=2)
            ax.set_xticks([4, 8, 17, 24, 33, 41])
            ax.set_xlabel('Предлагаемая нагрузка, запросов/с')
            ax.grid(alpha=.2)
    axes[0].set_title('Средний размер выполнения модели')
    axes[0].set_ylabel('Изображений на выполнение')
    axes[0].ticklabel_format(axis='y', style='plain', useOffset=False)
    axes[1].set_title('Выполнения с размером пакета > 1')
    axes[1].set_ylabel('Доля выполнений, %')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False)
    fig.suptitle('Фактическое пакетирование в основной серии', fontsize=16)
    fig.text(.5, .08, 'Сумма гистограмм трёх повторов на каждой нагрузке; среднее взвешено по выполнениям. Максимум: Triton 1, BentoML 2.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .12, 1, .94))
    fig.savefig(OUT/'batching.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for record in records:
        summary, manifest = record['summary'], record['manifest']
        if summary['offered_rps'] != 41:
            continue
        config = summary['configuration']
        ax = axes[0 if config == 'fastapi_no_batch' else 1]
        windows = summary['windows_10s']
        color = colors[list(LABELS).index(config)]
        ax.plot([w['start_ns']/1e9 for w in windows], [w['peak_pending'] for w in windows],
                color=color, linestyle=['-', '--', ':'][manifest['repetition']-1], alpha=.8,
                label=f"{LABELS[config]}, повтор {manifest['repetition']}")
    for ax, title in zip(axes, ['FastAPI: накопление ожидающих запросов', 'Остальные режимы: ограниченное ожидание']):
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Начало 10-секундного окна, с')
        ax.set_ylabel('Максимум ожидающих запросов клиента')
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=9)
    from matplotlib.lines import Line2D
    axes[1].legend([Line2D([], [], color=c) for c in colors[1:]], list(LABELS.values())[1:], frameon=False, fontsize=9)
    fig.suptitle('Клиентская очередь при 41 запросе/с — все три повтора', fontsize=16)
    fig.text(.5, .045, 'Сплошная / штриховая / пунктирная линия: повторы 1 / 2 / 3. Серверная очередь напрямую не измерена.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .94))
    fig.savefig(OUT/'pending.png', dpi=170)
    plt.close(fig)
    print('runs', sum(map(len, groups.values())), 'scheduled', sum(r['scheduled'] for runs in groups.values() for r in runs))
    for row in rows:
        print(f"{row['configuration']:22} {row['rate_rps']:4.0f} rps | p95 {row['p95_ms']:8.2f} ms | success {row['success_rps']:6.2f} rps | errors {row['failure_percent']:6.2f}% | SLO {row['slo_passes']}/3")


if __name__ == '__main__':
    main()
