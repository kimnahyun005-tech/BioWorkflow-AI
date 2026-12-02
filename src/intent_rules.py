"""BioWorkflow AI intent refinement (development patch, STEP 30).

Use only on development data when tuning rules. Keep the original held-out 50-case
assessment unchanged and evaluate revisions on an entirely new held-out set.
"""
import re
import unicodedata

EXPLICIT_PATTERNS = {
    "DEG": [
        r"차등\s*발현", r"\bDEG\b", r"발현량?\s*차이",
        r"발현.{0,12}(?:차이|달라지|다른)",
    ],
    "COEXPRESSION": [
        r"공동\s*발현", r"공발현", r"\bWGCNA\b",
        r"발현\s*(?:패턴|상관)",
    ],
    "DISEASE_GENE": [
        r"(?:질병|질환).{0,12}(?:관련|연관).{0,6}유전자",
    ],
    "COMPOUND_TARGET": [
        r"(?:약물|화합물|천연물|후보\s*물질).{0,16}(?:표적|타겟)"
        r".{0,18}(?:찾|탐색|예측|검색|조사|알아낸|알아내)",
    ],
    "PPI": [
        r"단백질.{0,6}상호\s*작용", r"단백질\s*(?:연관|상호작용)\s*네트워크",
        r"\bPPI\b",
    ],
    "ENRICHMENT": [
        r"(?:GO|KEGG)\s*(?:풍부도|경로|분석)", r"기능\s*풍부도",
        r"경로\s*풍부도", r"(?:GO|KEGG)\s*항목",
    ],
    "DOCKING": [r"분자\s*도킹", r"도킹", r"\bAutoDock\b"],
    "MD": [
        r"분자\s*동역학", r"동역학", r"\bMD\b", r"molecular\s+dynamics",
        r"(?<!\w)RMSD(?!\w)", r"(?<!\w)RMSF(?!\w)",
        r"(?<!\w)trajectory(?!\w)", r"궤적\s*(?:분석|파일)",
    ],
    "STRUCTURE_VIS": [
        r"3D\s*구조\s*시각화", r"3차원\s*구조\s*시각화",
        r"(?:PyMOL|py3Dmol)",
        r"(?:3D|3차원|입체)\s*구조.{0,12}(?:확인|시각화|그림|보)",
    ],
}

# A word like '이미' alone is not enough: it must be linked to an actual
# completion expression. Likewise, merely mentioning '도킹' does not request it.
BLOCK_EVENT = re.compile(
    r"(?P<excluded>"
    r"수행하지\s*않|진행하지\s*않|하지\s*않|하지\s*말|"
    r"하지말|안\s*(?:하|할|해)|제외하|빼고|필요\s*없"
    r")|(?P<completed>"
    r"끝냈|끝났|끝낸|마쳤|마친|완료했|완료한|"
    r"(?:수행|진행)\s*완료"
    r")",
    flags=re.IGNORECASE,
)


def _mentions(text):
    """Find every mention, not just the first mention of each intent."""
    all_matches = []
    for label, patterns in EXPLICIT_PATTERNS.items():
        found = []
        for pattern in patterns:
            found.extend(re.finditer(pattern, text, flags=re.IGNORECASE))
        # Within the same intent prefer the widest match for overlapping patterns.
        for match in sorted(found, key=lambda m: (m.start(), -(m.end() - m.start()))):
            if any(not (match.end() <= x["start"] or match.start() >= x["end"])
                   for x in all_matches if x["label"] == label):
                continue
            all_matches.append({"label": label, "start": match.start(), "end": match.end()})
    return sorted(all_matches, key=lambda x: (x["start"], x["end"]))


def _blocked_mentions(text, mentions):
    """Associate each exclusion/completion with all mentions preceding it
    in the same short clause. '도킹이랑 MD 시뮬레이션은 끝났어' applies to BOTH.
    """
    blocked = {"excluded": set(), "completed": set()}
    block_until = {}
    last_event_end = 0
    for event in BLOCK_EVENT.finditer(text):
        punctuation = max((text.rfind(c, 0, event.start()) for c in ".!?;,。\n"), default=-1)
        left = max(last_event_end, punctuation + 1, event.start() - 65)
        scoped = [m for m in mentions if m["start"] >= left and m["end"] <= event.start()]
        kind = "excluded" if event.group("excluded") else "completed"
        for mention in scoped:
            label = mention["label"]
            blocked[kind].add(label)
            block_until[(label, mention["start"], mention["end"])] = event.end()
        last_event_end = event.end()
    return blocked, block_until


def refine_intents(text, prediction):
    """Conservatively combine trained classifier output with scoped rules."""
    result = dict(prediction)
    result.update({
        "intent_labels": list(prediction.get("intent_labels", [])),
        "rule_added": [], "review_candidates": [],
        "excluded_intents": [], "completed_intents": [],
        "completed_subtasks": [], "needs_clarification": False,
    })
    if result.get("request_type") != "SPECIFIC_TASK":
        return result

    text = unicodedata.normalize("NFKC", text)
    mentions = _mentions(text)
    blocked, covered = _blocked_mentions(text, mentions)

    # A repeated intent mention AFTER the finished/negated action can be a
    # new request; only a mention scoped by the block event is suppressed.
    active_mentions = {m["label"] for m in mentions
                       if (m["label"], m["start"], m["end"]) not in covered}

    original = set(prediction.get("intent_labels", []))
    selected = (original | active_mentions) - (
        (blocked["excluded"] | blocked["completed"]) - active_mentions
    )

    # Distinguish completed MD simulation from requested trajectory analysis.
    # Avoid wrongly suppressing MD as a whole if RMSD/RMSF is being requested.
    md_analysis = bool(re.search(
        r"(?i)(?:RMSD|RMSF|trajectory|궤적).{0,32}(?:분석|계산|구하|평가|확인)|"
        r"(?:분석|계산).{0,20}(?:RMSD|RMSF|궤적)", text
    ))
    completed = set(blocked["completed"])
    if "MD" in completed and md_analysis:
        selected.add("MD")
        completed.remove("MD")
        result["completed_subtasks"].append("MD_SIMULATION")

    if "PPI" in active_mentions and "COEXPRESSION" in selected \
            and "COEXPRESSION" not in active_mentions:
        selected.remove("COEXPRESSION")
        result["review_candidates"].append("COEXPRESSION")

    scores = prediction.get("intent_scores", {})
    order = list(scores)
    result["intent_labels"] = [lab for lab in order if lab in selected]
    result["rule_added"] = [lab for lab in order if lab in selected and lab not in original]
    result["completed_intents"] = [lab for lab in order if lab in completed and lab not in selected]
    result["excluded_intents"] = [lab for lab in order if lab in blocked["excluded"] and lab not in selected]
    if not result["intent_labels"]:
        result["needs_clarification"] = True
    return result
