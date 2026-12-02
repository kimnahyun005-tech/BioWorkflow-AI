# GitHub 제출용 안전한 업로드 순서 (Windows PowerShell)

## 0. 제출 전에 반드시 할 일

- STEP 38 기준 운영 소스의 기능 수정 중단. **STEP 39 최초 평가 기록을 덮어쓰지 말 것**
- `scripts/check_submission.py` 실행해 누락 파일과 위험 파일 확인
- `README.md`의 `[확인]` 구간, 실제 모델 재현 절차, A/B/C 원본 비교표 채움
- `requirements.txt`는 실제 conda 환경에서 버전 확인 후 고정(제공 `scripts/freeze_project_deps.py` 사용 가능)
- 필요하다면 공개 가능한 **소형** 정제 학습 데이터와 분석 예제만 추가. 데이터 출처·사용권·개인정보 확인
- 서버 키, PEM 파일, `.env`, 비공개 원본 데이터, 대용량 모델, 실험 캐시·중간 ZIP은 업로드 금지

## 1. 개인 PC 프로젝트 폴더에 제출 파일 복사

이 ZIP은 **기존 전체 프로젝트 소스가 아니라 GitHub 제출 문서/검사 도구 키트**다. 프로젝트 루트에 README.md, requirements.txt, changes.md, .gitignore, docs/, scripts/를 복사한다. 기존 동일 파일이 있다면 **백업 후 내용을 병합**한다.

```powershell
cd C:\Users\kimna\DNLP_Bio_Tool
$py = "$env:USERPROFILE\anaconda3\envs\dnlp_tools\python.exe"
& $py .\scripts\check_submission.py
& $py .\scripts\freeze_project_deps.py --output requirements.lock.txt
& $py .\scripts\run_demo_5.py
```

## 2. Git 초기화 또는 현황 확인

```powershell
git status
# 'not a git repository' 메시지일 때만:
git init
git branch -M main
```

이미 Git 저장소라면 `git init`과 브랜치 변경을 반복할 필요 없다. `git remote -v`로 기존 remote를 확인한다.

## 3. 올릴 파일만 선택해서 스테이징

```powershell
git add README.md changes.md .gitignore requirements.txt docs scripts
git add src configs
# train/val 데이터 및 vocab.json은 파일 크기·개인정보·출처를 확인한 뒤 경로를 지정해 추가한다.
git status --short
git diff --cached --name-only
```

- 새로 생성한 실험 ZIP과 `models/*.joblib`, 개인 PEM 키가 스테이징에 없는지 확인한다.
- 실험 비교표, 오류 분석 10개, 새 입력 5개 예시는 `docs/` 하위 작은 파일로 정리한다.
- `git add .`는 위험 파일이 없는지 검사하기 전에는 피한다.

## 4. 커밋과 푸시

```powershell
git commit -m "Prepare BioWorkflow AI course submission"
git remote -v
# 원격 저장소가 아직 없는 경우 GitHub에서 새 저장소를 만든 후:
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

**주의:** `<YOUR_USERNAME>/<YOUR_REPO>`는 실제 정보를 입력해야 하며, 이미 origin이 있으면 `remote add`를 중복 실행하지 않는다. GitHub 인증은 사용자의 GitHub 설정에 따라 브라우저 로그인 또는 Credential Manager를 따른다.

## 5. GitHub 웹에서 마지막 확인

- README가 정상 렌더링되는지
- `src/`·`configs/`·재현 가능한 설치 및 실행 명령이 존재하는지
- 모델 재학습/다운로드 설명이 있는지
- `vocab.json`, 어휘 예시, 비교표, 실패 10사례, 새 입력 5개 결과가 포함되는지
- `changes.md`에 직접 수정·참고 코드·AI 사용·팀 역할이 명시됐는지
- GitHub 공개/비공개 설정이 적절한지. 비공개면 교수님께 권한 제공
- 별도로 **PDF 보고서 4–6페이지**와 GitHub URL 제출

