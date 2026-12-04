"""Rebuild omitted model joblib files without modifying tracked training metrics.

Usage (repository root):
    python scripts/retrain_models_for_submission.py

The helper trains in a temporary workspace, compares the outputs to the
committed validation metrics, then copies weights to the ignored models/ dir.
It refuses to overwrite an existing model.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("A", "B", "C")
MODELS = [f"model_{m}_{kind}.joblib" for m in NAMES for kind in ("type", "intent", "labels")]


def compare(a, b, key='metrics'):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            raise ValueError(f"{key}: keys differ: {set(a)^set(b)}")
        for k in a:
            compare(a[k], b[k], key+'.'+k)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(f"{key}: lengths differ")
        for i, (x,y) in enumerate(zip(a,b)):
            compare(x,y,f"{key}[{i}]")
    elif isinstance(a, (float,int)) and isinstance(b,(float,int)):
        if not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10):
            raise ValueError(f"{key}: saved={a}, rebuilt={b}")
    elif a != b:
        raise ValueError(f"{key}: saved={a!r}, rebuilt={b!r}")


def main():
    model_dir = ROOT / 'models'
    preexisting = [name for name in MODELS if (model_dir / name).exists()]
    if preexisting:
        raise SystemExit("중단: 기존 모델은 덮어쓰지 않습니다. models/ 에 이미 존재: " + ', '.join(preexisting))

    for path in [ROOT/'data'/'train_balanced.csv', ROOT/'data'/'val_balanced.csv',
                 *(ROOT/'src'/f'train_model_{m.lower()}.py' for m in NAMES),
                 *(ROOT/'results'/f'model_{m}_metrics.json' for m in NAMES)]:
        if not path.is_file():
            raise SystemExit(f"필수 파일 누락: {path}")

    with TemporaryDirectory(prefix='bioworkflow_retrain_') as temp:
        work = Path(temp)
        for folder in ('src', 'data', 'results', 'models'):
            (work/folder).mkdir()
        for name in ('train_balanced.csv', 'val_balanced.csv'):
            shutil.copy2(ROOT/'data'/name, work/'data'/name)
        for m in NAMES:
            script = f'train_model_{m.lower()}.py'
            shutil.copy2(ROOT/'src'/script, work/'src'/script)
            print('Training',m,'in isolated directory...',flush=True)
            run = subprocess.run([sys.executable, str(work/'src'/script)],
                                 cwd=work, capture_output=True, text=True,
                                 encoding='utf-8', errors='replace')
            if run.returncode:
                print(run.stdout[-4000:]); print(run.stderr[-4000:],file=sys.stderr)
                raise SystemExit(f"Model {m} failed: exit {run.returncode}")
            saved = json.loads((ROOT/'results'/f'model_{m}_metrics.json').read_text(encoding='utf-8-sig'))
            rebuilt = json.loads((work/'results'/f'model_{m}_metrics.json').read_text(encoding='utf-8-sig'))
            compare(saved,rebuilt, f'Model {m}')
            print(f'Model {m} validation metrics match: request Acc={rebuilt["request_type"]["accuracy"]:.4f}; intent macro-F1={rebuilt["intent"]["macro_f1"]:.4f}')

        model_dir.mkdir(exist_ok=True)
        for name in MODELS:
            if not (work/'models'/name).is_file():
                raise SystemExit(f"생성 모델 파일 누락: {name}")
        for name in MODELS:
            shutil.copy2(work/'models'/name,model_dir/name)
    print(f'완료: models/ 에 {len(MODELS)}개 파일 복원. 저장소의 결과 JSON/CSV는 변경하지 않았습니다.')

if __name__=='__main__': main()
