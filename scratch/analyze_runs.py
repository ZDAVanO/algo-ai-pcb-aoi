import os, re
from pathlib import Path
import json
from tensorboard.backend.event_processing import event_accumulator
import pandas as pd

root = Path('lightning_logs')
event_files = sorted(list(root.rglob('events.out.tfevents.*')))

records = []
for ef in event_files:
    rel = ef.parent.relative_to(root)
    folder_str = str(rel)
    
    preset = None
    for p in ['exp_2ch_baseline', 'exp_2ch_only_ref', 'exp_3ch_diff_lca', 'exp_3ch_ambiguous_lca', 
              'exp_3ch_no_ref', 'exp_3ch_only_diff', 'exp_4ch_lca_diff', 'exp_5ch_skel', 'exp_5ch_edges',
              'exp_3ch_diff', 'exp_3ch_lca',
              'exp_3ch_diff_lca_attention', 'exp_3ch_diff_lca_baseline', 'exp_3ch_diff_lca_loss_weight',
              'misaligned_exp_2ch_baseline', 'misaligned_exp_4ch_lca_diff']:
        if p in folder_str:
            preset = p
            break
            
    is_data_eff = 'data_efficiency' in folder_str
    
    seed_match = re.search(r'seed=(\d+)', folder_str)
    seed = int(seed_match.group(1)) if seed_match else None
    
    ts_match = re.search(r'ts=(\d+)', folder_str)
    ts = int(ts_match.group(1)) if ts_match else (50 if is_data_eff else 250)
    
    enc_match = re.search(r'enc=([a-zA-Z0-9_]+?)(?:_ic|\b)', folder_str)
    enc = enc_match.group(1) if enc_match else 'resnet18'
    
    try:
        ea = event_accumulator.EventAccumulator(str(ef), size_guidance={'scalars': 0})
        ea.Reload()
        tags = ea.Tags().get('scalars', [])
        epochs = 0
        best_iou = None
        best_f1 = None
        if 'val_iou' in tags:
            s = ea.Scalars('val_iou')
            epochs = len(s)
            best_iou = max(x.value for x in s)
        elif 'val_loss' in tags:
            s = ea.Scalars('val_loss')
            epochs = len(s)
        if 'val_defect_f1' in tags:
            s = ea.Scalars('val_defect_f1')
            best_f1 = max(x.value for x in s)
            
        records.append({
            'preset': preset,
            'is_de': is_data_eff,
            'enc': enc,
            'ts': ts,
            'seed': seed,
            'epochs': epochs,
            'best_iou': round(best_iou, 4) if best_iou is not None else None,
            'best_f1': round(best_f1, 4) if best_f1 is not None else None,
            'folder': folder_str,
            'size': ef.stat().st_size
        })
    except Exception as e:
        print('Error:', e)

df = pd.DataFrame(records)

print('=== 1. FULL DATASET (ts=250, ResNet18) MAIN ABLATION EXPERIMENTS ===')
m1 = df[(df['ts']==250) & (df['enc']=='resnet18') & (~df['is_de']) & (~df['preset'].str.startswith('misaligned', na=False)) & (~df['preset'].str.contains('attention|weight|baseline_ts', na=False))]
for preset, grp in m1.groupby('preset'):
    print(f"\nPreset: {preset} (Total runs: {len(grp)})")
    for _, r in grp.iterrows():
        print(f"  - seed={r['seed']}, epochs={r['epochs']}, best_val_iou={r['best_iou']}, best_val_f1={r['best_f1']}, folder={r['folder']}")

print('\n=== 2. DATA EFFICIENCY (ts=50, ResNet18) EXPERIMENTS ===')
m2 = df[df['is_de']]
for preset, grp in m2.groupby('preset'):
    print(f"\nPreset: {preset} (Total runs: {len(grp)})")
    for _, r in grp.iterrows():
        print(f"  - seed={r['seed']}, epochs={r['epochs']}, best_val_iou={r['best_iou']}, best_val_f1={r['best_f1']}, folder={r['folder']}")

print('\n=== 3. OTHER SPECIALIZED EXPERIMENTS ===')
m3 = df[~df.index.isin(m1.index) & ~df.index.isin(m2.index)]
for _, r in m3.iterrows():
    print(f"Preset: {r['preset']} | enc={r['enc']} | ts={r['ts']} | seed={r['seed']} | epochs={r['epochs']} | best_val_iou={r['best_iou']} | best_val_f1={r['best_f1']} | folder={r['folder']}")
