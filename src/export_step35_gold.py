#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exports two reviewed CSVs from the STEP35 workbook using Python stdlib only.

Run from project root after manual review:
    python src/export_step35_gold.py --check
    python src/export_step35_gold.py --export
"""
from __future__ import annotations
import argparse,csv,io,json,posixpath,zipfile,xml.etree.ElementTree as ET
from pathlib import Path
from step35_gold_validation import validate_gold_semantics,validate_dialogue_bindings

SRC=Path(__file__).resolve().parent
ROOT=SRC.parent
NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
PKG='{http://schemas.openxmlformats.org/package/2006/relationships}'

def col_index(cell_ref):
    n=0
    for c in cell_ref:
        if not c.isalpha():break
        n=n*26+(ord(c.upper())-64)
    return n-1

def get_xlsx_sheet_rows(xlsx, sheet_name):
    with zipfile.ZipFile(xlsx) as z:
        workbook=ET.fromstring(z.read('xl/workbook.xml'))
        sheet=next((s for s in workbook.findall(f'{NS}sheets/{NS}sheet') if s.attrib.get('name')==sheet_name),None)
        if sheet is None:raise ValueError(f'엑셀에서 {sheet_name} 시트를 찾을 수 없습니다')
        relid=sheet.attrib[f'{REL}id']
        relationships=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        targets={e.attrib['Id']:e.attrib['Target'] for e in relationships.findall(f'{PKG}Relationship')}
        target=targets[relid].lstrip('/')
        sheet_path=target if target.startswith('xl/') else posixpath.normpath(posixpath.join('xl',target))
        shared=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            strings=ET.fromstring(z.read('xl/sharedStrings.xml'))
            for si in strings.findall(f'{NS}si'):
                shared.append(''.join(t.text or '' for t in si.iter(f'{NS}t')))
        sheetroot=ET.fromstring(z.read(sheet_path))
        rows=[]
        for row in sheetroot.findall(f'{NS}sheetData/{NS}row'):
            d={}
            for cell in row.findall(f'{NS}c'):
                ix=col_index(cell.get('r','A1'))
                t=cell.attrib.get('t')
                val=cell.find(f'{NS}v')
                inline=cell.find(f'{NS}is')
                if t=='s' and val is not None:d[ix]=shared[int(val.text)]
                elif t=='inlineStr' and inline is not None:d[ix]=''.join(e.text or '' for e in inline.iter(f'{NS}t'))
                elif val is not None:d[ix]=val.text or ''
                else:d[ix]=''
            if d:
                rows.append([d.get(i,'') for i in range(max(d)+1)])
        return rows

def read_template_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);return list(r.fieldnames),list(r)

def read_review_sheet(path,sheet_name,required_fields,expected_count):
    values=get_xlsx_sheet_rows(path,sheet_name)
    if not values:raise ValueError(f'{sheet_name} 시트가 비어 있습니다')
    header=values[0]
    if any(col not in header for col in required_fields):
        raise ValueError(f'{sheet_name}: 필수 컬럼 누락 {sorted(set(required_fields)-set(header))}')
    rows=[]
    for entry in values[1:]:
        if not any(str(v).strip() for v in entry):continue
        d={k:str(entry[header.index(k)]) if header.index(k)<len(entry) and entry[header.index(k)] is not None else '' for k in required_fields}
        rows.append(d)
    if len(rows)!=expected_count:raise ValueError(f'{sheet_name}: {expected_count}개 행 필요. 실제 {len(rows)}')
    return rows

def export(xlsx,datadir,dry_run=False):
    goldcols,goldold=read_template_csv(datadir/'step35_holdout_64.csv')
    casecols,caseold=read_template_csv(datadir/'step35_dialogue_12.csv')
    gold=read_review_sheet(xlsx,'holdout_64',goldcols,64)
    cases=read_review_sheet(xlsx,'dialogue_12',casecols,12)
    if [r['id'] for r in gold]!=[r['id'] for r in goldold]:raise ValueError('Gold ID 변경 또는 정렬 오류')
    if [r['scenario_id'] for r in cases]!=[r['scenario_id'] for r in caseold]:raise ValueError('Dialogue ID 변경 또는 정렬 오류')
    # Labels are reviewed by the user. Structural/identity consistency is always checked.
    from evaluate_step35_holdout import validate_gold
    validate_gold(gold,approved=False)
    validate_dialogue_bindings(cases,gold,require_approved=False)
    stats={'gold_review_approved':sum(r['review_status']=='approved' for r in gold),
           'gold_tool_approved':sum(r['tool_rubric_status']=='approved' for r in gold),
           'dialogue_approved':sum(r['rubric_approval']=='approved' for r in cases)}
    if dry_run:
        gold_diff=sum(a!=b for a,b in zip(gold,goldold))
        dialogue_diff=sum(a!=b for a,b in zip(cases,caseold))
        print('CHECK PASS (구조 검사):',stats, '| XLSX↔CSV 차이 Gold',gold_diff,'대화',dialogue_diff)
        if gold_diff or dialogue_diff:
            print('동기화 필요: 검토 후 --export를 실행하세요 (현재 CSV는 변경되지 않았습니다).')
        return stats
    outdir=ROOT/'results/step35_holdout'
    if any((outdir/n).exists() for n in ('step35_summary.json','step35_classification_64.csv','step35_workflow_64.csv')):
        raise SystemExit('STEP35 예측 결과 파일 존재: 승인 CSV 덮어쓰기를 중단합니다')
    for name,cols,content in [('step35_holdout_64.csv',goldcols,gold),('step35_dialogue_12.csv',casecols,cases)]:
        path=datadir/name
        with path.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(content)
    print('EXPORT PASS: Gold/Dialogue CSV 동기화',stats)
    return stats

def main():
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true');mode.add_argument('--export',action='store_true')
    p.add_argument('--xlsx',type=Path,default=ROOT/'data/step35_holdout_64.xlsx')
    p.add_argument('--data-dir',type=Path,default=ROOT/'data')
    args=p.parse_args()
    export(args.xlsx,args.data_dir,dry_run=args.check)
if __name__=='__main__':main()
