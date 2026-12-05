from pathlib import Path
import pandas as pd
import statistics
from copy import deepcopy
from docx import Document
from docx.shared import Inches
from docx.table import Table


METRIC_COLUMNS = {
    'COCO_AP50': 'mAP@0.50 (COCO)',
    'COCO_AP50_95': 'mAP@0.50:0.95 (COCO)',
    'VOC_AP50_integral': 'mAP@0.50 (VOC, Integral)',
}
S0_REPORTED = {
    'VOC': ['87.17 ± 0.35', '65.23 ± 0.26', '93.80 ± 0.12'],
    'RTTS': ['48.54 ± 0.41', '31.85 ± 0.26', '61.81 ± 0.49'],
}


def mean_sd(values):
    valid = [float(value) for value in values if value is not None]
    if not valid:
        return '—'
    mean = statistics.mean(valid)
    if len(valid) == 1:
        return f'{mean:.2f}'
    return f'{mean:.2f} ± {statistics.stdev(valid):.2f}'


def make_tables(scores, class_names):
    seeds = sorted(scores)
    seed_label = ', '.join(map(str, seeds))
    datasets = ('VOC', 'RTTS')
    metric_headers = list(METRIC_COLUMNS.values())
    class_headers = [label.replace('mAP', 'AP', 1) for label in metric_headers]
    overalls = {
        dataset: [
            mean_sd([scores[seed][dataset][key] for seed in seeds])
            for key in METRIC_COLUMNS
        ]
        for dataset in datasets
    }
    overall = [[dataset, seed_label, *overalls[dataset]] for dataset in datasets]
    by_seed = [
        [dataset, seed, *(scores[seed][dataset][key] for key in METRIC_COLUMNS)]
        for seed in seeds for dataset in reversed(datasets)
    ]
    tables = {
        'overall': ('Overall Results', ['Dataset', 'Seeds', *metric_headers], overall),
        'by_seed': ('Results by Seed', ['Dataset', 'Seed', *metric_headers], by_seed),
    }
    for dataset in datasets:
        rows = []
        for label in class_names:
            metrics = [scores[seed][dataset] for seed in seeds]
            columns = [
                [row['COCO_per_class'][label][key] for row in metrics]
                for key in ('AP50', 'AP50_95')
            ]
            columns.append([row['VOC_per_class'][label]['AP50_integral'] for row in metrics])
            rows.append([label, seed_label, *(mean_sd(values) for values in columns)])
        tables[f'per_class_{dataset.lower()}'] = (
            f'Per-Class AP on {dataset}', ['Class', 'Seeds', *class_headers], rows
        )
    if seeds == [0, 1, 2]:
        rows = []
        for dataset in datasets:
            baseline = S0_REPORTED[dataset]
            delta = [
                f'{statistics.mean([scores[seed][dataset][key] for seed in seeds]) - float(s0.split()[0]):+.2f}'
                for key, s0 in zip(METRIC_COLUMNS, baseline)
            ]
            rows.extend([
                [dataset, 'S0 (reported)', *baseline],
                [dataset, 'S1-ref', *overalls[dataset]],
                [dataset, 'Δ S1-ref − S0', *delta],
            ])
        tables['comparison_s0'] = (
            'Comparison with S0 (reported)', ['Dataset', 'Model', *metric_headers], rows
        )
    return tables

def fill_word_table(table, headers, rows):
    data = [headers, *rows]
    while len(table.rows) > len(data):
        table._tbl.remove(table.rows[-1]._tr)
    if len(table.rows) != len(data):
        raise ValueError('The result has more rows than the S0 template table.')
    for row, values in zip(table.rows, data):
        for cell, value in zip(row.cells, values):
            cell.paragraphs[0].runs[0].text = (
                f'{value:.2f}' if isinstance(value, float) else str(value)
            )


def make_report_document(template, tables, evaluated_seeds):
    document = Document(template)
    title = 'S1-ref P-A Evaluation Results'
    document.paragraphs[0].runs[0].text = title
    document.core_properties.title = title
    summary = document.paragraphs[1]
    if evaluated_seeds != [0, 1, 2]:
        seed_text = ', '.join(map(str, evaluated_seeds))
        spread = ' Mean ± sample SD is shown.' if len(evaluated_seeds) > 1 else ''
        summary.runs[0].text = f'Scores are reported on a 0–100 scale. Partial results for seeds {seed_text}.' + spread
    for table, key in zip(document.tables, ('overall', 'by_seed', 'per_class_voc', 'per_class_rtts')):
        _, headers, rows = tables[key]
        fill_word_table(table, headers, rows)

    if 'comparison_s0' in tables:
        title, headers, rows = tables['comparison_s0']
        document.add_heading(title, level=1)
        table_xml = deepcopy(document.tables[1]._tbl)
        document.element.body.insert_element_before(table_xml, 'w:sectPr')
        table = Table(table_xml, document)
        fill_word_table(table, headers, rows)
        widths = (0.65, 1.30, 1.45, 1.75, 1.75)
        for column, width in zip(table.columns, widths):
            column.width = Inches(width)
        for row in table.rows:
            for cell, width in zip(row.cells, widths):
                cell.width = Inches(width)

    document.add_heading('Notes', level=1)
    document.add_paragraph(
        'S1-ref uses IA-YOLO pseudo-depth at contrast ratios of 0.70–0.80 (Light) and 0.45–0.55 (Dense). The YOLOX-S EMA checkpoint '
        'at epoch 80 is evaluated on 2,734 clean P-A VOC2007 test images and 4,322 RTTS images. '
        'COCO includes difficult boxes. VOC Integral ignores difficult matches. '
        'Confidence threshold 0.01, NMS IoU 0.65.'
    )
    if 'comparison_s0' in tables:
        document.add_paragraph(
            'S0 values are from the reported S0 tables. '
            'Delta is the S1-ref mean minus the reported S0 mean, in percentage points.'
        )
    return document


def export_report(scores, report_root, class_names):
    if not scores:
        print("No evaluation results are available to report.")
        return
    tables = make_tables(scores, class_names)
    evaluated_seeds = sorted(scores)
    full = evaluated_seeds == [0, 1, 2]
    table_root = report_root/(
        'all_seeds' if full else 'partial_seeds_' + '_'.join(map(str, evaluated_seeds))
    )
    table_root.mkdir(parents=True, exist_ok=True)
    for key, (title, headers, rows) in tables.items():
        frame = pd.DataFrame(rows, columns=headers)
        print(title)
        print((frame.round(2) if key == 'by_seed' else frame).to_string(index=False))
        frame.to_csv(table_root/f'{key}.csv', index=False, encoding='utf-8-sig')

    template = Path(__file__).parent / "s0_word_template.docx"
    report_path = table_root/'S1_Ref_Controlled_C_P-A_Evaluation_Results.docx'
    make_report_document(template, tables, evaluated_seeds).save(report_path)
    print('Report:', report_path)
    print('CSV tables:', table_root)
    if not full:
        print('The S0 comparison requires results for all three seeds.')
