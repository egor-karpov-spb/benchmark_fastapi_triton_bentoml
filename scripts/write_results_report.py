"""Сформировать русский отчёт по проверенным метрикам и графикам."""
from collections import defaultdict
from statistics import median

from scripts.analyze_results import OUT, ROOT, read, table

NAMES = {'fastapi_no_batch': 'FastAPI', 'triton_no_batch': 'Triton без пакетирования',
         'bentoml_no_batch': 'BentoML без пакетирования', 'triton_batch': 'Triton с пакетированием',
         'bentoml_batch': 'BentoML с пакетированием'}


def md_table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'] +
                     ['| '+' | '.join(map(str, row))+' |' for row in rows])


def main():
    import csv
    frozen = read(ROOT/'configs/frozen/resnet18-cpu-json-v1.json')
    records = read(OUT/'recomputed_runs.json')
    summary = {(r['configuration'], r['rate_rps']):r for r in read(OUT/'summary.json')}
    grouped = defaultdict(list)
    for record in records:
        grouped[(record['manifest']['configuration'], record['summary']['offered_rps'])].append(record)
    batches = read(OUT/'batches.json')
    capacity = list(csv.DictReader((OUT/'capacity.csv').open(encoding='utf-8-sig')))
    direct = list(csv.DictReader((OUT/'direct.csv').open(encoding='utf-8-sig')))
    at41 = []
    for config, name in NAMES.items():
        row = summary[(config, 41)]
        at41.append([name, f"{row['p95_ms']:.2f}", f"{row['success_rps']:.2f}",
                     f"{row['cohort_success_rps']:.2f}", f"{row['failure_percent']:.2f}",
                     f"{row['cpu_percent']:.2f}", f"{row['memory_mib']:.1f}"])
    effects = []
    for framework in ('triton','bentoml'):
        base_mode, batch_mode = frozen['modes'][framework+'_no_batch'], frozen['modes'][framework+'_batch']
        for key in ('layout','replicas','intra_op_threads','inter_op_threads','execution_mode','graph_optimization','spin_wait','provider'):
            if base_mode[key] != batch_mode[key]:
                raise ValueError(f'Batching comparison topology mismatch: {framework}/{key}')
        for rate in frozen['rates']:
            for repetition in (1,2,3):
                a = next(r['summary'] for r in grouped[(framework+'_no_batch',rate)] if r['manifest']['repetition']==repetition)
                b = next(r['summary'] for r in grouped[(framework+'_batch',rate)] if r['manifest']['repetition']==repetition)
                effects.append(dict(framework=framework, rate_rps=rate, repetition=repetition,
                                    unbatched_p95_ms=a['request_latency']['p95_ms'],
                                    batched_p95_ms=b['request_latency']['p95_ms'],
                                    p95_change_ms=b['request_latency']['p95_ms']-a['request_latency']['p95_ms'],
                                    p95_change_percent=100*(b['request_latency']['p95_ms']/a['request_latency']['p95_ms']-1),
                                    completion_change_rps=b['completion_throughput_rps']-a['completion_throughput_rps'],
                                    failure_change_percentage_points=100*(b['failure_fraction']-a['failure_fraction'])))
    table('batching_effect_per_repeat.csv', effects)
    effect_rows = []
    for framework in ('triton','bentoml'):
        for rate in frozen['rates']:
            a,b = summary[(framework+'_no_batch',rate)],summary[(framework+'_batch',rate)]
            effect_rows.append([framework, rate, f"{a['p95_ms']:.2f}", f"{b['p95_ms']:.2f}",
                                f"{b['p95_ms']-a['p95_ms']:+.2f}", f"{100*(b['p95_ms']/a['p95_ms']-1):+.2f}%"])
    batch_rows = [[NAMES[r['configuration']],f"{r['rate_rps']:.0f}",r['configured_max'],r['observed_max'],
                   f"{r['mean_batch']:.6f}",f"{r['multi_execution_percent']:.5f}",f"{r['multi_image_percent']:.5f}",r['histogram']]
                  for r in batches if r['configuration'] in ('triton_batch','bentoml_batch')]
    variability = []
    for config,name in NAMES.items():
        for rate in frozen['rates']:
            r = summary[(config,rate)]
            variability.append([name,rate,f"{r['p95_ms']:.2f}",f"{r['p95_ms_min']:.2f}–{r['p95_ms_max']:.2f}",
                                f"{r['failure_percent_min']:.2f}–{r['failure_percent_max']:.2f}",f"{r['slo_passes']}/3"])
    overload = []
    for record in sorted(grouped[('fastapi_no_batch',41)],key=lambda r:r['manifest']['repetition']):
        s,m=record['summary'],record['manifest']
        overload.append([m['cell'],m['repetition'],m['run_id'],f"{s['request_latency']['p95_ms']:.2f}",
                         f"{100*s['failure_fraction']:.2f}",f"{s['completion_throughput_rps']:.2f}",
                         f"{s['queue']['first_third_client_median']} → {s['queue']['last_third_client_median']}"])
    configs = [[NAMES[c], v['layout'], v['replicas'], v['intra_op_threads'],v['max_batch_size'],
                f"{v['batch_latency_option']}={v['batch_latency']}" if v['batch_latency_option'] else 'выключено'] for c,v in frozen['modes'].items()]
    totals = {config:sum(r['executions'] for r in batches if r['configuration']==config) for config in ('triton_batch','bentoml_batch')}
    bounds = {'tested pass/fail bracket': 'между проверенными успешной и неуспешной точками',
              'lower bound only': 'только нижняя оценка'}
    template = (ROOT/'docs/templates/RESULTS.ru.md.in').read_text(encoding='utf-8')
    report = template.format(
        frozen_hash=read(OUT/'audit.json')['frozen_sha256'],
        fastapi_version=frozen['versions']['fastapi'], bentoml_version=frozen['versions']['bentoml'],
        triton_version=frozen['versions']['triton_release'], ort_version=frozen['versions']['onnxruntime'],
        config_table=md_table(['Конфигурация','Схема','Реплики','Потоки intra-op','Максимум пакета','Управление пакетированием'],configs),
        at41_table=md_table(['Конфигурация','p95, мс','Успешных ответов/с внутри окна','Успехов/с с учётом ожидания','Ошибки, %','Средний CPU, % квоты','Средняя память, МиБ'],at41),
        batch_table=md_table(['Режим','Нагрузка, 1/с','Настроенный максимум','Наблюдаемый максимум','Изображений на выполнение','Многокадровых выполнений, %','Изображений в группах, %','Гистограмма: размер → число'],batch_rows),
        triton_executions=f"{totals['triton_batch']:,}".replace(',', ' '),
        bentoml_executions=f"{totals['bentoml_batch']:,}".replace(',', ' '),
        effect_table=md_table(['Фреймворк','Нагрузка, 1/с','p95 без пакетов, мс','p95 с пакетами, мс','Разность, мс','Изменение'],effect_rows),
        capacity_table=md_table(['Конфигурация','Наибольшая успешная нагрузка, 1/с','Следующая неуспешная точка, 1/с','Интерпретация'],
            [[NAMES[r['configuration']],r['highest_tested_passing_rps'],r['next_tested_failing_rps'] or 'не достигнута',bounds[r['bound']]] for r in capacity]),
        overload_table=md_table(['Ячейка','Повтор','Идентификатор прогона','p95, мс','Ошибки, %','Успешных ответов/с внутри окна','Ожидание: первая → последняя треть'],overload),
        variability_table=md_table(['Конфигурация','Нагрузка, 1/с','Медиана p95, мс','Диапазон p95, мс','Диапазон ошибок, %','Прошли SLO'],variability),
        direct_table=md_table(['Потоки ORT intra-op','Медиана p50, мс','Медиана p95, мс','Последовательный инференс, изображений/с'],
            [[r['threads'],f"{float(r['p50_ms']):.3f}",f"{float(r['p95_ms']):.3f}",f"{float(r['images_per_second']):.3f}"] for r in direct]),
    )
    (OUT/'RESULTS.md').write_text(report, encoding='utf-8')
    print(f'Отчёт сохранён: {OUT / "RESULTS.md"}')


if __name__ == '__main__':
    main()
