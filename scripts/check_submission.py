"""Non-destructive submission preflight. Does not call git add/commit/push or edit files."""
from __future__ import annotations
import os
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
SKIP_DIRS={".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", "models", "cache", "tmp", "temp", "node_modules"}
DANGER_EXT={".pem", ".key", ".p12", ".pfx"}
DANGER_NAMES={".env", "credentials.json", "id_rsa", "id_ed25519"}
REQUIRED={
 "README.md":"README",
 "changes.md":"변경 및 참고 코드·AI 사용",
 "requirements.txt":"환경",
 ".gitignore":"불필요한/민감 파일 제외",
 "src/app.py":"웹",
 "src/workflow_engine.py":"추론",
 "configs/tool_catalog.json":"도구 카탈로그",
}
MODEL_FILES=("model_C_type.joblib","model_C_intent.joblib","model_C_labels.joblib")

def warn(msg): print("[WARN]",msg)
def ok(msg): print("[ OK ]",msg)

def walk_files():
    for here,dirs,files in os.walk(PROJECT):
        dirs[:]=[x for x in dirs if x not in SKIP_DIRS]
        for name in files:
            path=Path(here)/name
            if path.is_file(): yield path

def main():
    print("BioWorkflowAI preflight — read only\nProject:",PROJECT,"\n")
    missing=[]
    for item,why in REQUIRED.items():
        p=PROJECT/item
        (ok if p.is_file() else warn)(f"{item} — {why}" + ("" if p.is_file() else " [MISSING]"))
        if not p.is_file(): missing.append(item)

    py=[f for f in (PROJECT/"src").glob("*.py")] if (PROJECT/"src").exists() else []
    trainings=[f.name for f in py if any(x in f.name.lower() for x in ("train","preprocess","vocab","prepare","token"))]
    if trainings: ok("학습/전처리 관련 파일 후보: "+", ".join(trainings[:15]))
    else: warn("확인 가능한 src/ 학습·어휘·전처리 코드 이름이 없음; 다른 폴더에 있는지 확인 필요")
    vocabs=[p.relative_to(PROJECT) for p in walk_files() if p.name=="vocab.json"]
    if vocabs: ok("vocab.json 발견: "+", ".join(map(str,vocabs[:8])))
    else: warn("vocab.json 미발견 — 교수님 필수 제출 항목")
    models=[PROJECT/"models"/f for f in MODEL_FILES]
    if all(p.exists() for p in models): ok("로컬 추론용 모델 3개 존재 (Git에는 제외)")
    else: warn("로컬 모델 파일 누락 — README에 학습/다운로드 방법 필요")

    big=[]; dangerous=[]
    for path in walk_files():
        rel=path.relative_to(PROJECT)
        try: size=path.stat().st_size
        except OSError: continue
        if size>20*1024*1024: big.append((str(rel),round(size/(1024*1024),1)))
        name=path.name.lower()
        if path.suffix.lower() in DANGER_EXT or name in DANGER_NAMES or (name.startswith('.env')):
            dangerous.append(str(rel))
    if big: warn("20 MiB 초과 파일 (공개·업로드 대상인지 확인): "+str(big[:25]))
    else: ok("20 MiB 초과 파일 없음 (모델 폴더 제외)")
    if dangerous: warn("비밀키/환경 파일 후보 발견; 절대 commit하지 말 것: "+str(dangerous[:25]))
    else: ok("알려진 비밀키 파일명 없음 (파일 내용 보안 검사는 별도 필요)")

    try:
        proc=subprocess.run(["git","ls-files"],cwd=PROJECT,capture_output=True,text=True,check=False,timeout=10)
        if proc.returncode==0:
            tracked=proc.stdout.splitlines()
            risk=[p for p in tracked if Path(p).suffix.lower() in DANGER_EXT or Path(p).name.lower() in DANGER_NAMES or p.startswith('models/')]
            if risk: warn("이미 Git에서 추적하는 위험 파일: "+str(risk))
            else: ok(f"Git 추적 파일 {len(tracked)}개 — 알려진 키/모델 이름 없음")
        else: warn("아직 Git 저장소가 아니거나 git 접근 불가")
    except (OSError,subprocess.TimeoutExpired): warn("git 명령 검사 생략")
    print("\nChecklist: SUBMISSION_CHECKLIST.md / docs/GITHUB_UPLOAD_GUIDE.md")
    print("No files were changed.")
    if missing: print("MISSING REQUIRED:",", ".join(missing))

if __name__=="__main__":
    main()
