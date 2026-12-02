"""Read the current Streamlit app's decision functions without starting its UI.
This is a projection/simulation, NOT a browser click test.
"""
import ast
import json
import re
import unicodedata
from pathlib import Path
from types import SimpleNamespace

APP_FUNCS = ('seed_answers_from_query','next_question','should_show_step','step_status','preparation_tasks','filtered_connections','normalize','interpret_answer')
ENGINE_FUNCS = ('order_intents','select_workflow_steps','get_workflow_connections')


def extract_functions(source, names, env):
    tree=ast.parse(Path(source).read_text(encoding='utf-8-sig'), filename=str(source))
    nodes={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names}
    missing=set(names)-set(nodes)
    if missing:raise RuntimeError(f'{source}에 함수가 없습니다: {sorted(missing)}')
    if any(nodes[k].decorator_list for k in names):raise RuntimeError('UI 판단 함수에 데코레이터가 추가되었습니다: 수동 검토 필요')
    namespace=dict(env)
    exec(compile(ast.Module(body=[nodes[k] for k in names],type_ignores=[]),str(source),'exec'),namespace)
    return {k:namespace[k] for k in names}


def load_ui(root):
    root=Path(root)
    app_path=root/'src'/'app.py';engine_path=root/'src'/'workflow_engine.py'
    if not app_path.exists() or not engine_path.exists():raise RuntimeError('src/app.py / src/workflow_engine.py가 필요합니다')
    tree=ast.parse(app_path.read_text(encoding='utf-8-sig'))
    assignments=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='QUESTIONS' for t in n.targets)]
    if len(assignments)!=1:raise RuntimeError('app.py의 QUESTIONS 선언을 찾지 못했습니다')
    qenv={}
    exec(compile(ast.Module(body=assignments,type_ignores=[]),str(app_path),'exec'),qenv)
    session=SimpleNamespace(bio_answers={},bio_inferred_answers={})
    eng=extract_functions(engine_path,ENGINE_FUNCS,{})
    app=extract_functions(app_path,APP_FUNCS,{'st':SimpleNamespace(session_state=session),'re':re,
         'unicodedata':unicodedata,'QUESTIONS':qenv['QUESTIONS'],'get_workflow_connections':eng['get_workflow_connections']})
    return SimpleNamespace(app=app,engine=eng,session=session,questions=qenv['QUESTIONS'])


def reset_seed(ui,text,pred,catalog):
    ui.session.bio_answers={};ui.session.bio_inferred_answers={}
    labels=[x for x in pred.get('intent_labels',[]) if x in catalog.get('intents',{})]
    if pred.get('request_type')!='SPECIFIC_TASK' or pred.get('needs_clarification') or not labels:return []
    ordered=ui.engine['order_intents'](labels,catalog)
    ui.app['seed_answers_from_query'](text,pred)
    return ordered


def project(ui,ordered,pred,catalog,answers):
    cards=[];preps=[]
    for label in ordered:
        preps += [{'intent':label,'title':title,'detail':detail}
                 for title,detail in ui.app['preparation_tasks'](label,answers)]
        for step in ui.engine['select_workflow_steps'](label,catalog['intents'][label]['workflow_steps'],pred):
            if not ui.app['should_show_step'](label,step,answers):continue
            status=ui.app['step_status'](label,step,answers)
            cards.append({'intent':label,'step_id':step['id'],'status':status,'tool_options':list(dict.fromkeys(step['tool_ids'])),
                          'active':status.startswith(('사용자 선택 단계','요청된 기본 단계'))})
    edges=[[r['before'],r['after']] for r in ui.app['filtered_connections'](ordered,answers,catalog,pred)]
    active_cards=[c for c in cards if c['active']]
    # The distinction matters: 'visible' contains conditional cards; 'active'
    # contains selected/default workflow steps; OR groups remain unresolved.
    active_groups=[c['tool_options'] for c in active_cards]
    singleton_active=sorted({c['tool_options'][0] for c in active_cards if len(c['tool_options'])==1})
    unresolved_groups=[c['tool_options'] for c in active_cards if len(c['tool_options'])>1]
    return {'ordered_intents':ordered,'answers':dict(answers),'inferred_answers':dict(ui.session.bio_inferred_answers),
            'next_question_key':ui.app['next_question'](ordered,answers) if ordered else None,
            'cards':cards,'edges':edges,'preparations':preps,
            'visible_tool_ids':sorted({t for c in cards for t in c['tool_options']}),
            'active_tool_groups':active_groups,
            'active_tool_candidate_ids':sorted({t for c in active_cards for t in c['tool_options']}),
            'unambiguous_active_tool_ids':singleton_active,
            'unresolved_active_alternative_groups':unresolved_groups,
            'active_step_count':len(active_cards)}


def maximum_group_matching(required_groups, cards):
    """One-to-one matching of AND-groups to UI cards; alternatives are OR."""
    assigned={}
    def match(i,seen):
        for j,card in enumerate(cards):
            if j in seen or not set(required_groups[i]).intersection(card['tool_options']):continue
            seen.add(j)
            if j not in assigned or match(assigned[j],seen):
                assigned[j]=i;return True
        return False
    for i in range(len(required_groups)):match(i,set())
    return len(assigned)
