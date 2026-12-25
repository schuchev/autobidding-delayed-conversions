"""Собрать план test из результатов validation и записать его в results/."""
import hashlib
import json
from pathlib import Path

BASELINES = Path('results/validation/selected.json')
ADAPTIVE = Path('results/paired_validation/selected.json')
WINDOWS = Path('results/window_validation/selected.json')
OUTPUT = Path('results/experiment_plan.json')


def load_selected(path):
    if not path.exists():
        raise SystemExit(f'Нет {path}. Сначала выполните соответствующий подбор на validation.')
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def main():
    baselines, baseline_hash = load_selected(BASELINES)
    adaptive, adaptive_hash = load_selected(ADAPTIVE)
    windows, windows_hash = load_selected(WINDOWS)
    for method in ('constant', 'linear'):
        if not baselines.get(method) or not baselines[method].get('params'):
            raise SystemExit(f'Нет допустимых параметров для {method}; проверьте результаты validation.')
    for method in ('cpa', 'cpa_pacing'):
        if not adaptive.get(method) or adaptive[method].get('chosen_wait') is None:
            raise SystemExit(f'Нет допустимых параметров или окна для {method}; проверьте validation.')
        for window in ('0', '6', '12', '24'):
            if not windows.get(method, {}).get(window):
                raise SystemExit(f'Нет допустимой настройки для {method}, W={window}; проверьте validation.')
    plan = {
        'purpose': 'Итоговое парное сравнение; параметры выбраны на validation',
        'budget': 1000.0, 'target_cpa': 5.0, 'hours': 168, 'auctions_per_hour': 1000,
        'seed_split': 'test 2000–2039',
        'methods': {name: adaptive[name] for name in ('cpa', 'cpa_pacing')},
        'tuned_windows': {name: {w: windows[name][w]['params'] for w in ('0', '6', '12', '24')}
                          for name in ('cpa', 'cpa_pacing')},
        'baselines': {name: baselines[name]['params'] for name in ('constant', 'linear')},
        'scenarios': [
            {'name': 'мгновенная регистрация', 'mean_delay': 0.0, 'shift_multiplier': 1.0},
            {'name': 'задержка 6 ч', 'mean_delay': 6.0, 'shift_multiplier': 1.0},
            {'name': 'задержка 24 ч', 'mean_delay': 24.0, 'shift_multiplier': 1.0},
            {'name': 'задержка 6 ч и падение конверсии', 'mean_delay': 6.0, 'shift_multiplier': 0.5},
        ],
        'shift_definition': 'Во второй половине вероятность покупки падает вдвое, прогноз не меняется.',
        'selection': 'Все параметры и окна выбраны на validation при задержке 6 часов.',
        'validation_sha256': {str(BASELINES): baseline_hash, str(ADAPTIVE): adaptive_hash,
                              str(WINDOWS): windows_hash},
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        raise SystemExit(f'{OUTPUT} уже существует. Проверьте прежний план; файл не перезаписан.')
    OUTPUT.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'План сохранён: {OUTPUT}')


if __name__ == '__main__':
    main()
