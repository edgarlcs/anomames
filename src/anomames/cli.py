from __future__ import annotations
import argparse,json,os,shutil
from pathlib import Path
from anomames.config import DEFAULT_CONFIG,PROJECT_ROOT,load_config

def parser():
    root=argparse.ArgumentParser(); root.add_argument('--config',default=str(DEFAULT_CONFIG)); commands=root.add_subparsers(dest='command',required=True); commands.add_parser('hardware')
    prep=commands.add_parser('prepare'); prep.add_argument('--profile',choices=['pilot','full'],default='pilot'); prep.add_argument('--validate-all',action='store_true')
    run=commands.add_parser('train'); run.add_argument('--model',choices=['fre','patchcore','dinomaly'],required=True); run.add_argument('--profile',choices=['pilot','full'],default='pilot')
    report=commands.add_parser('report'); report.add_argument('--profile',choices=['pilot','full'],default='pilot'); allcmd=commands.add_parser('all'); allcmd.add_argument('--profile',choices=['pilot','full'],default='pilot'); return root

def make_report(profile):
    import pandas as pd
    from anomames.plots import plot_curves
    from anomames.report import build_report
    root=PROJECT_ROOT/'artifacts'; predictions={}
    for name in ('fre','patchcore','dinomaly'):
        path=root/name/profile/'test_predictions.csv'
        if path.exists(): predictions[name]=pd.read_csv(path)
    if not predictions: raise FileNotFoundError(f'No {profile} predictions')
    plot_curves(predictions,root/'plots'); return build_report(root)

def main():
    os.environ.setdefault('MPLCONFIGDIR',str(PROJECT_ROOT/'.mplconfig')); args=parser().parse_args(); config=load_config(args.config)
    if args.command=='hardware':
        from anomames.hardware import write_hardware_snapshot
        print(json.dumps(write_hardware_snapshot(PROJECT_ROOT/'artifacts'/'hardware.json'),indent=2))
    elif args.command=='prepare':
        from anomames.runner import prepare
        print(json.dumps(prepare(config,args.profile,args.validate_all),indent=2))
    elif args.command=='train':
        from anomames.runner import train
        print(train(config,args.model,args.profile))
    elif args.command=='report': print(make_report(args.profile))
    else:
        from anomames.runner import prepare,train
        prepare(config,args.profile)
        for name in ('fre','patchcore','dinomaly'): train(config,name,args.profile)
        print(make_report(args.profile))
if __name__=='__main__': main()
