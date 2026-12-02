# -*- coding: utf-8 -*-
"""STEP35 gold consistency checks; not a substitute for human biological review."""
from __future__ import annotations
import hashlib, json
from collections import Counter


def _arr(row, field, key):
    try:
        value=json.loads(row.get(field,'') or '[]')
    except (ValueError,TypeError) as e:
        raise ValueError(f'{key}: {field} JSON 오류: {e}') from e
    if not isinstance(value,list):
        raise ValueError(f'{key}: {field}는 JSON 배열이어야 합니다')
    return value


def _pairs(items, key, field, allowed):
    for v in items:
        if not isinstance(v,list) or len(v)!=2 or any(not isinstance(s,str) or not s for s in v):
            raise ValueError(f'{key}: {field}에 [앞, 뒤] 문자열 쌍 필요')
        if v[0] == v[1]:
            raise ValueError(f'{key}: {field} 자기 자신으로의 순서 관계 금지: {v}')
        if not set(v).issubset(allowed):
            raise ValueError(f'{key}: {field} 항목 {v}가 필수 그룹/분석 목적에 없음')
    seq=[tuple(p) for p in items]
    if len(seq)!=len(set(seq)):
        raise ValueError(f'{key}: {field} 중복 관계')
    return set(seq)


def _acyclic(edges,key,field):
    graph={}
    for a,b in edges:graph.setdefault(a,set()).add(b)
    exploring=set();finished=set()
    def visit(node):
        if node in exploring:raise ValueError(f'{key}: {field} 순환 의존성')
        if node in finished:return
        exploring.add(node)
        for child in graph.get(node,()):visit(child)
        exploring.remove(node);finished.add(node)
    for node in graph:visit(node)


def validate_gold_semantics(rows):
    """Reject unscorable/rubric-inconsistent gold, not biological uncertainty."""
    for r in rows:
        ident=r['id']; intents={x.strip() for x in r['intent_labels'].split('|') if x.strip()}
        groups=_arr(r,'required_tool_groups_json',ident)
        for g in groups:
            if not isinstance(g,list) or not g or any(not isinstance(t,str) or not t.strip() for t in g):
                raise ValueError(f'{ident}: OR 필수 도구 그룹이 올바르지 않습니다: {g}')
            if len(g)!=len(set(g)):raise ValueError(f'{ident}: OR 그룹에 중복 도구가 있습니다')
        candidates={t for g in groups for t in g}
        edge=_pairs(_arr(r,'required_edges_json',ident),ident,'required_edges_json',intents)
        tool_edge=_pairs(_arr(r,'required_tool_edges_json',ident),ident,'required_tool_edges_json',candidates)
        forbidden=_pairs(_arr(r,'forbidden_edges_json',ident),ident,'forbidden_edges_json',intents)
        parallel=_pairs(_arr(r,'parallel_group_json',ident),ident,'parallel_group_json',intents)
        forbidden_tools=_arr(r,'forbidden_tool_ids_json',ident)
        if any(not isinstance(t,str) for t in forbidden_tools):
            raise ValueError(f'{ident}: forbidden_tool_ids_json은 문자열 배열이어야 합니다')
        if set(forbidden_tools)&candidates:
            raise ValueError(f'{ident}: 동일한 도구가 필수와 금지에 중복 지정됨')
        if edge&forbidden:raise ValueError(f'{ident}: 필수 연결과 금지 연결이 중복됨')
        for a,b in parallel:
            if {(a,b),(b,a)} - forbidden:
                raise ValueError(f'{ident}: 병렬 {a},{b}는 양방향 의존성 금지를 명시해야 합니다')
        _acyclic(edge,ident,'required_edges_json')
        _acyclic(tool_edge,ident,'required_tool_edges_json')
    return True


def validate_dialogue_bindings(cases, gold, require_approved=False):
    if len(cases)!=12:
        raise ValueError(f'대화 시나리오는 12개가 필요합니다. 현재 {len(cases)}개')
    ids=[r['scenario_id'] for r in cases]
    if ids != [f'S{i:02d}' for i in range(1,13)]:
        raise ValueError('시나리오는 S01~S12 순서와 중복 없는 ID가 필요합니다')
    ref={r['id']:r for r in gold}
    for c in cases:
        sid=c['scenario_id'];rid=c['source_id']
        if rid not in ref:raise ValueError(f'{sid}: source_id {rid}가 홀드아웃에 없습니다')
        r=ref[rid]
        expected_sha=hashlib.sha256(r['text'].encode('utf-8')).hexdigest()
        if c.get('source_text_sha256','')!=expected_sha:
            raise ValueError(f'{sid}: source_id가 존재하지만 연결된 질문 원문이 다릅니다 ({rid}); source_text_sha256 확인')
        if c.get('source_intents')!=r['intent_labels']:
            raise ValueError(f'{sid}: source_id {rid}의 분석 목적이 시나리오에 고정된 목적과 다릅니다')
        if c.get('expected_type')!=r['request_type']:
            raise ValueError(f'{sid}: 기대 요청 유형이 source_id와 불일치')
        approved=c.get('rubric_approval')
        if approved not in ('pending','approved','needs_revision'):
            raise ValueError(f'{sid}: rubric_approval 상태 오류')
        if require_approved and approved!='approved':
            raise ValueError(f'{sid}: 정답 검토 승인이 필요합니다 (현재 {approved})')
        source_tools={t for g in _arr(r,'required_tool_groups_json',rid) for t in g}
        groups=_arr(c,'required_active_groups_json',sid)
        if groups and r['request_type']!='SPECIFIC_TASK':
            raise ValueError(f'{sid}: 비구체적 요청에 필수 도구 그룹')
        for g in groups:
            if not isinstance(g,list) or not g or not set(g).intersection(source_tools):
                raise ValueError(f'{sid}: source_id {rid} Gold와 호환되지 않는 필수 도구: {g}')
        source_required=_pairs(_arr(r,'required_edges_json',rid),rid,'required_edges_json',set(r['intent_labels'].split('|')))
        scenario_required=_pairs(_arr(c,'required_edges_json',sid),sid,'required_edges_json',set(r['intent_labels'].split('|')))
        if not scenario_required.issubset(source_required):
            raise ValueError(f'{sid}: 참조 문항에 없는 선행 분석 연결을 요구')
        source_tool_required=_pairs(_arr(r,'required_tool_edges_json',rid),rid,'required_tool_edges_json',source_tools)
        scenario_tool_required=_pairs(_arr(c,'required_tool_edges_json',sid),sid,'required_tool_edges_json',source_tools)
        if not scenario_tool_required.issubset(source_tool_required):
            raise ValueError(f'{sid}: 참조 문항에 없는 세부 도구 선후관계를 요구')
        source_forbid=_pairs(_arr(r,'forbidden_edges_json',rid),rid,'forbidden_edges_json',set(r['intent_labels'].split('|')))
        scenario_forbid=_pairs(_arr(c,'forbidden_edges_json',sid),sid,'forbidden_edges_json',set(r['intent_labels'].split('|')))
        if not scenario_forbid.issubset(source_forbid):
            raise ValueError(f'{sid}: 참조 Gold에 없는 금지 연결 관계')
        _arr(c,'forbidden_questions_json',sid)
        _arr(c,'forbidden_visible_tools_json',sid)
        for fld in ('answers_json','expected_inferred_json'):
            try: val=json.loads(c.get(fld,'') or '{}')
            except ValueError as e:raise ValueError(f'{sid}: {fld} JSON 오류') from e
            if not isinstance(val,dict):raise ValueError(f'{sid}: {fld}는 객체이어야 합니다')
    return Counter(c.get('rubric_approval') for c in cases)


def active_tool_edge_score(cards,required_edges,active_only=True):
    """A displayed-but-unselected tool does not fulfill a required execution order."""
    positions={}
    for index,card in enumerate(cards):
        if active_only and not card.get('active',False):continue
        for tool in card.get('tool_options',[]):positions.setdefault(tool,[]).append(index)
    return sum(any(i<j for i in positions.get(a,[]) for j in positions.get(b,[]))
               for a,b in required_edges)


def conflicting_intent_edges(actual,forbidden,parallel=()):
    actual={tuple(pair) for pair in actual}
    disallowed={tuple(pair) for pair in forbidden}
    for a,b in parallel:disallowed.update(((a,b),(b,a)))
    return sorted([list(pair) for pair in actual&disallowed])
