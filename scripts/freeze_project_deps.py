"""현재 파이썬 환경에서 *사용한 것으로 확인된 기본 패키지*의 실제 버전만 기록한다.
실제 학습 스크립트의 추가 라이브러리 여부는 별도로 확인해야 한다.
"""
from __future__ import annotations
import argparse
from importlib import metadata
from pathlib import Path

PACKAGE_NAMES = ("streamlit", "numpy", "scikit-learn", "joblib", "pandas", "openpyxl")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="requirements.lock.txt")
    args=p.parse_args()
    output=Path(args.output)
    found=[]
    missing=[]
    for name in PACKAGE_NAMES:
        try:
            found.append(f"{name}=={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            missing.append(name)
    output.write_text("# Captured from the user's actual active Python environment.\n" + "\n".join(found) + "\n", encoding="utf-8")
    print(f"[OK] wrote {output}: {len(found)} pinned packages")
    if missing:
        print("[WARN] packages not installed in this interpreter:",", ".join(missing))
        print("       Verify you are using the intended conda environment.")
    print("[NOTE] Inspect training/preprocessing imports for other dependencies before submission.")

if __name__=="__main__":
    main()
