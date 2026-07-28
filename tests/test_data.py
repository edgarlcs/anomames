import pandas as pd
from anomames.data import stratified_indices

def test_stratified_indices_are_balanced_and_reproducible():
    samples=pd.DataFrame({'label_index':[0]*10+[1]*10}); first=stratified_indices(samples,8,42); second=stratified_indices(samples,8,42)
    assert first.tolist()==second.tolist(); assert samples.iloc[first].label_index.value_counts().to_dict()=={0:4,1:4}

def test_full_profile_keeps_every_index():
    assert stratified_indices(pd.DataFrame({'label_index':[0,0,1]}),None,42).tolist()==[0,1,2]
