from __future__ import annotations
import copy,json,random,time
from pathlib import Path
from typing import Any
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score,roc_auc_score
from anomames.config import PROJECT_ROOT,resolve_project_path
from anomames.data import build_datamodule,validate_dataset,write_manifests
from anomames.metrics import evaluate_predictions,stratified_bootstrap_ci
from anomames.plots import plot_score_distribution

def absolute_config(config):
    result=copy.deepcopy(config); result['dataset']['root']=str(resolve_project_path(result['dataset']['root'])); return result

def prepare(config,profile,validate_all=False):
    config=absolute_config(config); dm=build_datamodule(config,profile,config['models']['patchcore']); dm.prepare_data(); dm.setup(); out=PROJECT_ROOT/'artifacts'/'manifests'/profile; write_manifests(dm,out); result=validate_dataset(dm,validate_all); (out/'validation.json').write_text(json.dumps(result,indent=2)); return result

def build_model(name,opt):
    from anomalib.models import Dinomaly,Fre,Patchcore
    if name=='fre': return Fre(pre_processor=Fre.configure_pre_processor((opt['image_size'],)*2))
    if name=='patchcore': return Patchcore(backbone='wide_resnet50_2',layers=['layer2','layer3'],coreset_sampling_ratio=opt['coreset_sampling_ratio'],num_neighbors=opt['num_neighbors'],pre_processor=Patchcore.configure_pre_processor((opt['image_size'],)*2))
    if name=='dinomaly': return Dinomaly(precision=opt['precision'],pre_processor=Dinomaly.configure_pre_processor((opt['image_size'],)*2,crop_size=opt['crop_size']))
    raise ValueError(name)

def trainer_options(name,profile,opt):
    result={'num_sanity_val_steps':0,'deterministic':True}
    if name=='fre': result['max_epochs']=opt['pilot_max_epochs'] if profile=='pilot' else opt['max_epochs']
    elif name=='dinomaly': result.update(max_steps=opt['max_steps'][profile],max_epochs=-1)
    return result

def as_list(value):
    if isinstance(value,torch.Tensor): return value.detach().cpu().reshape(-1).tolist()
    if isinstance(value,np.ndarray): return value.reshape(-1).tolist()
    return list(value)

def prediction_frame(engine,model,loader):
    predictions=engine.predict(model=model,dataloaders=loader,return_predictions=True); rows=[]
    if predictions is None: raise RuntimeError('No predictions returned')
    for batch in predictions:
        for path,label,score in zip(batch.image_path,as_list(batch.gt_label),as_list(batch.pred_score),strict=True): rows.append({'image_path':str(path),'label':int(label),'score':float(score)})
    if not rows: raise RuntimeError('Empty predictions'); return pd.DataFrame(rows)
    return pd.DataFrame(rows)

def train(config,name,profile):
    from anomalib.engine import Engine
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed']); torch.cuda.manual_seed_all(config['seed'])
    config=absolute_config(config); opt=config['models'][name]; dm=build_datamodule(config,profile,opt); dm.prepare_data(); dm.setup(); out=PROJECT_ROOT/'artifacts'/name/profile; out.mkdir(parents=True,exist_ok=True); write_manifests(dm,out/'manifests')
    model=build_model(name,opt); engine=Engine(accelerator='gpu',devices=1,default_root_dir=out/'lightning',logger=False,enable_progress_bar=True,**trainer_options(name,profile,opt))
    torch.cuda.reset_peak_memory_stats(); started=time.perf_counter(); engine.fit(model=model,datamodule=dm); train_seconds=time.perf_counter()-started
    val=prediction_frame(engine,model,dm.val_dataloader()); started=time.perf_counter(); test=prediction_frame(engine,model,dm.test_dataloader()); infer_seconds=time.perf_counter()-started
    val.to_csv(out/'validation_predictions.csv',index=False); test.to_csv(out/'test_predictions.csv',index=False); metrics=evaluate_predictions(val,test); labels=test.label.to_numpy(); scores=test.score.to_numpy(); boot=config['report']
    metrics['auroc_ci_low'],metrics['auroc_ci_high']=stratified_bootstrap_ci(labels,scores,roc_auc_score,samples=boot['bootstrap_samples'],confidence=boot['confidence'],seed=config['seed'])
    metrics['aupr_ci_low'],metrics['aupr_ci_high']=stratified_bootstrap_ci(labels,scores,average_precision_score,samples=boot['bootstrap_samples'],confidence=boot['confidence'],seed=config['seed'])
    metrics.update(train_seconds=train_seconds,inference_seconds=infer_seconds,images_per_second=len(test)/infer_seconds,peak_vram_gb=torch.cuda.max_memory_allocated()/1024**3,test_images=len(test),profile=profile)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); plot_score_distribution(test,float(metrics['threshold']),out/'plots',name); return out
