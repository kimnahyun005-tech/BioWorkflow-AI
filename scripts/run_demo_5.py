"""Run five *demonstration* inputs and save actual CLI output; does not compute test metrics.

Run from repository root: python scripts/run_demo_5.py
"""
from __future__ import annotations
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/"docs"/"DEMO_5_ACTUAL_OUTPUT.md"
CASES=[
    ("DEG", "사람 간세포에서 약물 투여군과 대조군의 RNA-seq 카운트가 있어요. 조건별로 발현이 달라진 유전자를 검정할 방법을 알려주세요."),
    ("COEXPRESSION", "샘플별 발현 행렬을 준비했어요. 함께 변하는 유전자 모듈을 찾아 임상 점수와 관련성을 분석하고 싶습니다."),
    ("ENRICHMENT", "선별해 둔 유전자 72개가 특정 GO 생물학적 과정에 많이 모여 있는지 분석하려고 해요."),
    ("DOCKING", "표적 단백질 PDB 구조와 리간드 3D 파일이 준비돼 있습니다. 가능한 결합 포즈를 계산하는 순서를 알려주세요."),
    ("MD analysis", "이미 시뮬레이션한 trajectory와 topology 파일이 있어요. 새 MD 계산은 하지 않고 잔기별 RMSF만 구하고 싶습니다."),
]

def main():
    env=os.environ.copy()
    env["PYTHONPATH"]=str(ROOT)+os.pathsep+env.get("PYTHONPATH","")
    cli=ROOT/"src"/"workflow_engine.py"
    if not cli.exists():
        print(f"[ERROR] CLI not found: {cli}",file=sys.stderr)
        return 2
    lines=["# 새 입력 5개 시연 — 실제 실행 출력", "", "이 파일은 학습/테스트 평가 점수에 포함하지 않는다.", ""]
    failed=0
    for idx,(title,query) in enumerate(CASES,1):
        cmd=[sys.executable,str(cli),"--text",query]
        proc=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True,timeout=120,encoding="utf-8",errors="replace")
        failed+=int(proc.returncode!=0)
        lines.extend([f"## {idx}. {title}", "", "**입력:** "+query, "", "**출력:**", "", "```text", (proc.stdout or "(stdout 없음)").rstrip(), "```", ""])
        if proc.returncode:
            lines.extend([f"**실행 오류 (exit {proc.returncode}):**", "", "```text",proc.stderr.rstrip(),"```",""])
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text("\n".join(lines),encoding="utf-8")
    print(f"[{'WARN' if failed else 'OK'}] wrote {OUT} / failed runs={failed}")
    if failed:
        print("모델 파일, 패키지 설치, PYTHONPATH를 확인한 후 다시 실행하세요.")
    return 1 if failed else 0

if __name__=="__main__":
    raise SystemExit(main())
