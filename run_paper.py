"""Training and evaluation of tongue image and clinical text models."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import pandas as pd

ROOT = Path(__file__).resolve().parent
IMAGE = ['resnet18', 'vgg11', 'densenet121', 'efficientnet_b0']
TEXT = ['bert_base_chinese', 'tcm_bert', 'zy_bert']
FUSION = ['concat', 'gated', 'token_region_cross_attention']


def apply_profile(code):
    from configs import base_hparams as H
    profile = json.loads((ROOT / 'profiles' / f'{code}.json').read_text(encoding='utf8'))
    for key, value in profile.items():
        setattr(H, key, value)
    return profile


def prepare_data(csv_path, output, split_csv=None):
    from configs import experiment as E
    from gynmm.data import prepare_splits
    from PIL import Image
    csv_path = Path(csv_path).resolve()
    frame = pd.read_csv(csv_path, dtype={'sample_id': str})
    required = {'sample_id', 'image_path', 'text', 'label', 'source', 'pregnancy'}
    if not required <= set(frame):
        raise ValueError(f'Missing columns: {required-set(frame)}')
    if frame[list(required)].isna().any().any() or frame.sample_id.duplicated().any():
        raise ValueError('Missing values or duplicate sample IDs.')
    if not frame.label.isin([0, 1]).all() or not frame.pregnancy.isin([0, 1]).all():
        raise ValueError('label and pregnancy must be 0 or 1.')
    if frame.text.str.strip().eq('').any():
        raise ValueError('Empty clinical text.')
    if frame.text.str.contains('脾肾两虚证', regex=False).any():
        raise ValueError('Remove diagnostic-label text before modelling; audit other leakage manually.')
    frame.image_path = frame.image_path.map(lambda x: str((csv_path.parent / str(x)).resolve()))
    for path in frame.image_path:
        with Image.open(path) as im:
            im.verify()
    if frame.image_path.duplicated().any():
        raise ValueError('The same image is assigned to multiple rows.')
    frame['stratify_key'] = frame.label.astype(str)+'_'+frame.source.astype(str)+'_'+frame.pregnancy.astype(str)
    frame['diagnosis'] = ''
    datadir = output / 'data'
    datadir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(datadir / 'manifest.csv', index=False)
    E.OUTPUT_ROOT = output
    if split_csv:
        splits = pd.read_csv(split_csv, dtype={'sample_id': str})
        validate_splits(frame, splits)
        splits.to_csv(datadir/'split_assignments.csv', index=False)
    else:
        apply_profile('vgg11')
        prepare_splits(force=True)
        splits = pd.read_csv(datadir/'split_assignments.csv', dtype={'sample_id': str})
        validate_splits(frame, splits)
    return frame, splits


def validate_splits(frame, splits):
    if not {'sample_id','split','fold'} <= set(splits):
        raise ValueError('Split file needs sample_id, split, fold.')
    if splits.sample_id.duplicated().any() or set(splits.sample_id) != set(frame.sample_id):
        raise ValueError('Split assignments must match every input patient exactly once.')
    if not splits.split.isin(['test','trainval']).all():
        raise ValueError('Unknown split name.')
    if not (splits.loc[splits.split=='test','fold']==0).all():
        raise ValueError('Test patients must use fold 0.')
    development = splits.loc[splits.split=='trainval','fold']
    if set(development) != {1,2,3,4,5}:
        raise ValueError('Development folds must be 1 through 5.')
    if (splits.split=='test').sum()==0:
        raise ValueError('Empty test set.')


def select(records, split):
    from gynmm.selection import select_best
    return select_best(records, split)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, help='CSV schema documented in docs/data_schema.md')
    p.add_argument('--splits', help='Existing patient-level split assignments; strongly preferred for replay')
    p.add_argument('--models', type=Path, default=Path('pretrained_models'))
    p.add_argument('--output', type=Path, default=Path('outputs/paper'))
    p.add_argument('--stage', choices=['data','image','text','fusion','explain','all'], default='data')
    p.add_argument('--selection-split',choices=['test','val'],default='test',help='test replays the archived study policy; val is a different development protocol')
    p.add_argument('--max-cases',type=int,default=20)
    args=p.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    frame,splits=prepare_data(args.input,output,args.splits)
    if args.stage=='data':
        print(f'Validated {len(frame)} patients; files in {output / "data"}');return
    from gynmm.training import run_candidate_cv
    from gynmm.explainability import generate_explanations
    from gynmm.types import ModelSpec
    stages=['image','text','fusion','explain'] if args.stage=='all' else [args.stage]
    selection=output/'selection';selection.mkdir(exist_ok=True)
    def chosen(name):return json.loads((selection/f'best_{name}.json').read_text(encoding='utf8'))
    for stage in stages:
        if stage=='explain':
            codes=[('best_image',chosen('image')),('best_text',chosen('text'))]
            codes += [('fusion_'+code, json.loads((output/'stage_03_fusion/candidates'/code/'candidate_summary.json').read_text(encoding='utf8'))) for code in FUSION]
            for name,rec in codes:
                apply_profile(rec['code']);spec=ModelSpec.from_dict(rec['spec'])
                taskstage={'image':'stage_01_image','text':'stage_02_text','multimodal':'stage_03_fusion'}[spec.task]
                generate_explanations(spec,output/taskstage/'candidates'/rec['code'],frame,splits,output/'stage_04_final/explanations'/name,args.max_cases)
            continue
        codes={'image':IMAGE,'text':TEXT,'fusion':FUSION}[stage];records=[]
        for code in codes:
            hp=apply_profile(code)
            if stage=='image':spec=ModelSpec(task='image',image_backbone=code,code=code)
            elif stage=='text':
                folder={'bert_base_chinese':'bert-base-chinese','tcm_bert':'tcm-bert','zy_bert':'ZY-BERT'}[code]
                spec=ModelSpec(task='text',text_model_name=code,text_model_path=str(args.models.resolve()/folder),code=code)
            else:
                bi,bt=chosen('image'),chosen('text')
                spec=ModelSpec(task='multimodal',image_backbone=bi['spec']['image_backbone'],text_model_name=bt['spec']['text_model_name'],text_model_path=bt['spec']['text_model_path'],fusion_mode=code,code=code)
            number={'image':1,'text':2,'fusion':3}[stage]
            target=output/f'stage_{number:02}_{stage}'/'candidates'/code;target.mkdir(parents=True,exist_ok=True)
            # Each invocation is a fresh run; do not silently reuse results from another profile.
            if (target/'candidate_summary.json').exists():raise FileExistsError(f'Use a fresh output directory: {target}')
            identity={'configuration':{'spec':spec.to_dict(),'hparams':hp},'input_sha256':hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),'selection_split':args.selection_split}
            (target/'run_identity.json').write_text(json.dumps(identity,ensure_ascii=False,indent=2),encoding='utf8')
            init=None
            if stage=='fusion':
                init={fold:[output/'stage_01_image/candidates'/bi['code']/f'fold_{fold}/best.pth',output/'stage_02_text/candidates'/bt['code']/f'fold_{fold}/best.pth'] for fold in range(1,6)}
            records.append(run_candidate_cv(spec,frame,splits,target,evaluate_test=True,resume=False,init_paths_by_fold=init))
        (selection/f'best_{stage}.json').write_text(json.dumps(select(records,args.selection_split),ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':main()
