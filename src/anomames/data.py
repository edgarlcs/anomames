from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from PIL import Image

def stratified_indices(samples: pd.DataFrame, limit: int | None, seed: int) -> np.ndarray:
    if limit is None or limit >= len(samples): return np.arange(len(samples), dtype=int)
    rng=np.random.default_rng(seed); labels=samples['label_index'].astype(int).to_numpy(); unique=np.unique(labels)
    if len(unique)==1: return np.sort(rng.choice(len(samples), size=limit, replace=False))
    groups={label:np.flatnonzero(labels==label) for label in unique}; base=limit//len(groups); selected=[]; remainder=limit
    for label in sorted(groups):
        count=min(base,len(groups[label])); selected.append(rng.choice(groups[label],size=count,replace=False)); remainder-=count
    if remainder:
        used=np.concatenate(selected); available=np.setdiff1d(np.arange(len(samples)),used); selected.append(rng.choice(available,size=remainder,replace=False))
    return np.sort(np.concatenate(selected))

def limit_dataset(dataset: Any, limit: int | None, seed: int) -> None:
    dataset.samples=dataset.samples.iloc[stratified_indices(dataset.samples,limit,seed)].reset_index(drop=True)
    # anomalib 2.5.1 incorrectly infers segmentation for maskless BMAD Chest.
    dataset.samples['mask_path']=''
    dataset.samples.attrs['task']='classification'

def build_datamodule(config: dict[str,Any], profile: str, model_config: dict[str,Any]):
    from anomalib.data import BMAD
    limits=config['profiles'][profile]
    class LimitedBMAD(BMAD):
        def _setup(self, stage=None):
            super()._setup(stage)
            limit_dataset(self.train_data,limits['train_limit'],config['seed'])
            limit_dataset(self.val_data,limits['val_limit'],config['seed']+1)
            limit_dataset(self.test_data,limits['test_limit'],config['seed']+2)
    return LimitedBMAD(root=config['dataset']['root'],category=config['dataset']['category'],train_batch_size=model_config['train_batch_size'],eval_batch_size=model_config['eval_batch_size'],num_workers=config['dataset']['num_workers'],seed=config['seed'])

def write_manifests(dm: Any, output: Path) -> dict[str,int]:
    output.mkdir(parents=True,exist_ok=True); counts={}
    for split,dataset in [('train',dm.train_data),('validation',dm.val_data),('test',dm.test_data)]:
        dataset.samples.to_csv(output/f'{split}.csv',index=False); counts[split]=len(dataset.samples)
    (output/'counts.json').write_text(json.dumps(counts,indent=2),encoding='utf-8'); return counts

def validate_dataset(dm: Any, all_images: bool=False) -> dict[str,Any]:
    frames=[dm.train_data.samples,dm.val_data.samples,dm.test_data.samples]; combined=pd.concat(frames,ignore_index=True); paths=[Path(p) for p in combined.image_path]
    missing=[str(p) for p in paths if not p.is_file()]
    if missing: raise FileNotFoundError(f'{len(missing)} images missing; first: {missing[0]}')
    checked=paths if all_images else paths[:min(64,len(paths))]; sizes={}; modes={}
    for path in checked:
        with Image.open(path) as image:
            key=f'{image.width}x{image.height}'; sizes[key]=sizes.get(key,0)+1; modes[image.mode]=modes.get(image.mode,0)+1
    sets=[set(frame.image_path.astype(str)) for frame in frames]
    if any(sets[a]&sets[b] for a,b in ((0,1),(0,2),(1,2))): raise ValueError('Dataset splits overlap')
    if set(dm.train_data.samples.label_index.astype(int))!={0}: raise ValueError('Training split is not normal-only')
    return {'total':len(combined),'checked_images':len(checked),'sizes':sizes,'modes':modes,'split_counts':dict(zip(('train','validation','test'),map(len,frames)))}

