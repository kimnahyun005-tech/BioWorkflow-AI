#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for STEP35 gold, dialogue binding, freeze, and tool ordering."""
from __future__ import annotations
import csv,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
SRC=Path(__file__).resolve().parents[1]/'src'
DATA=SRC.parent/'data'
sys.path.insert(0,str(SRC))
import evaluate_step35_holdout as ev
from step35_gold_validation import validate_dialogue_bindings,active_tool_edge_score,conflicting_intent_edges

class GoldValidationTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.gold=ev.read_csv(DATA/'step35_holdout_64.csv')
  cls.cases=ev.read_csv(DATA/'step35_dialogue_12.csv')
 def clone_gold(self):return [dict(r) for r in self.gold]
 def clone_cases(self):return [dict(r) for r in self.cases]
 def test_corrected_files_valid(self):
  ev.validate_gold(self.gold);validate_dialogue_bindings(self.cases,self.gold)
 def test_h034_wrong_tool_edge_rejected(self):
  rows=self.clone_gold();rows[33]['required_tool_edges_json']='[["openmm","mdanalysis"]]'
  with self.assertRaisesRegex(ValueError,'필수 그룹/분석 목적'):ev.validate_gold(rows)
 def test_h018_edge(self):
  self.assertEqual(json.loads(self.gold[17]['required_tool_edges_json']),[['cytoscape','cytonca']])
 def test_h019_cytoscape_not_required(self):
  self.assertEqual(json.loads(self.gold[18]['required_tool_groups_json']),[['string']])
 def test_h020_edges(self):
  self.assertEqual(json.loads(self.gold[19]['required_tool_edges_json']),[['string','cytoscape'],['cytoscape','cytonca']])
 def test_h032_edges(self):
  self.assertEqual(json.loads(self.gold[31]['required_tool_edges_json']),[['openmm','mdanalysis']])
 def test_h034_no_tool_edges(self):
  self.assertEqual(json.loads(self.gold[33]['required_tool_edges_json']),[])
 def test_sources(self):
  self.assertEqual({r['scenario_id']:r['source_id'] for r in self.cases if r['scenario_id'] in ('S04','S05','S06','S07','S08')},
    {'S04':'H018','S05':'H021','S06':'H026','S07':'H029','S08':'H031'})
 def test_each_bad_source_rejected(self):
  for sid,bad in [('S04','H020'),('S05','H024'),('S06','H029'),('S07','H031'),('S08','H033')]:
   with self.subTest(sid=sid):
    cases=self.clone_cases();cases[int(sid[1:])-1]['source_id']=bad
    with self.assertRaisesRegex(ValueError,'원문이 다릅니다'):validate_dialogue_bindings(cases,self.gold)
 def test_wrong_source_intent_rejected(self):
  cases=self.clone_cases();cases[6]['source_intents']='DOCKING'
  with self.assertRaisesRegex(ValueError,'분석 목적'):validate_dialogue_bindings(cases,self.gold)
 def test_wrong_expected_tool_rejected(self):
  cases=self.clone_cases();cases[5]['required_active_groups_json']='[["mdanalysis"]]'
  with self.assertRaisesRegex(ValueError,'Gold와 호환되지 않는'):validate_dialogue_bindings(cases,self.gold)
 def test_s10_two_direction_forbidden(self):
  banned=json.loads(self.cases[9]['forbidden_edges_json'])
  self.assertEqual({tuple(p) for p in banned},{('DEG','COEXPRESSION'),('COEXPRESSION','DEG')})
  self.assertEqual(conflicting_intent_edges([['COEXPRESSION','DEG']],banned),[['COEXPRESSION','DEG']])
 def test_parallel_one_direction_rejected(self):
  rows=self.clone_gold();rows[37]['forbidden_edges_json']='[["DEG","COEXPRESSION"]]'
  with self.assertRaisesRegex(ValueError,'양방향'):ev.validate_gold(rows)
 def test_displayed_inactive_does_not_satisfy_order(self):
  cards=[{'active':False,'tool_options':['openmm']},{'active':True,'tool_options':['mdanalysis']}]
  self.assertEqual(active_tool_edge_score(cards,[['openmm','mdanalysis']],True),0)
  self.assertEqual(active_tool_edge_score(cards,[['openmm','mdanalysis']],False),1)
 def test_both_active_order(self):
  cards=[{'active':True,'tool_options':['openmm']},{'active':True,'tool_options':['mdanalysis']}]
  self.assertEqual(active_tool_edge_score(cards,[['openmm','mdanalysis']],True),1)
  self.assertEqual(active_tool_edge_score(cards[::-1],[['openmm','mdanalysis']],True),0)
 def test_no_automatic_approval(self):
  self.assertEqual(sum(r['review_status']=='approved' for r in self.gold),0)
  self.assertEqual(sum(r['rubric_approval']=='approved' for r in self.cases),0)
 def test_freeze_guard_and_rubric_integrity(self):
  with tempfile.TemporaryDirectory() as td:
   base=Path(td)
   for name in ev.FROZEN_SOURCE:
    f=base/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(name,encoding='utf-8')
   for names in ev.MODEL_FILES.values():
    for name in names:
     f=base/'models'/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(name,encoding='utf-8')
   gold=self.clone_gold();cases=self.clone_cases()
   with patch.object(ev,'ROOT',base):
    manifest=base/'results/step35_holdout/frozen_manifest.json'
    with self.assertRaisesRegex(ValueError,'승인'):ev.freeze(gold,cases,manifest)
    for r in gold:r.update(review_status='approved',tool_rubric_status='approved')
    for c in cases:c['rubric_approval']='approved'
    ev.freeze(gold,cases,manifest)
    self.assertEqual(ev.check_freeze(gold,cases,manifest)['status'],'FROZEN_BEFORE_FIRST_EVALUATION')
    changed=[dict(r) for r in gold];changed[0]['required_tool_groups_json']='[["wgcna"]]'
    with self.assertRaisesRegex(SystemExit,'Gold 정답'):ev.check_freeze(changed,cases,manifest)
    # Changing dialogue rubric also invalidates the frozen manifest.
    another=[dict(c) for c in cases];another[3]['reviewer_notes']='바뀐 검토 문장'
    with self.assertRaisesRegex(SystemExit,'대화 시나리오 정답'):ev.check_freeze(gold,another,manifest)
    ev.freeze(gold,cases,manifest,rebaseline=True)
    archived=list(manifest.parent.glob('frozen_manifest_pre_fix_*.json'))
    self.assertEqual(len(archived),1)
    (manifest.parent/'step35_summary.json').write_text('{}',encoding='utf-8')
    with self.assertRaisesRegex(SystemExit,'평가 산출물'):ev.freeze(gold,cases,manifest,rebaseline=True)

if __name__=='__main__':unittest.main(verbosity=2)
