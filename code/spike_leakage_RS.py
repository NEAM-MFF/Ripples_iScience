### SPIKE LEAKAGE INTO THE RIPPLE BAND: PHASE LOCKING TO NEIGHBOURING CHANNELS (RS) ###
#
# For every unit of sua_prop_all, the ripple-band (RB) phase locking and the high/low RB envelope firing-rate ratio
# (same measures as in Figure 3, SUA_RS_prop_pkl_create.py) are computed with the RB signal of every channel of the
# array, not only of the unit's own channel. Neighbouring electrodes (400 um apart) do not record the unit's spikes,
# so their RB signal is free of spike leakage. Also stored: the spike-triggered average of the z-scored RB signal on the
# own channel and on the neighbouring channels, and the RB phase-locking value (PLV) between all channel pairs.
#
# Usage:  python spike_leakage_RS.py $SLURM_ARRAY_TASK_ID     (7 tasks, one per RS recording)
# Output: {DF_FOLDER}/spike_leakage_RS/monkey{M}_date_{D}.pkl  -> {'units': DataFrame, 'plv': DataFrame}

import sys
import os
import yaml
import numpy as np
import pandas as pd
from functions_analysis import load_block, sig_block_to_arr, spike_block_to_arr, circular_avg, aux_RB_noise_prop

CODE_FOLDER = '/CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds'
DF_FOLDER = '/CSNG/studekat/ripple_paper_clean_submit/dataframes_new_thresholds'
with open(f'{CODE_FOLDER}/params_analysis.yml') as f:
    params = yaml.safe_load(f)
DATA_FOLDER = params['data_folder']

SPACING_UM = 400
NEIGH_MAX_UM = 600          # 8 neighbouring electrodes (400 and 566 um)
STA_MS = 25
MAX_STA_SPIKES = 20000
PLV_STEP_MS = 10

tasks = [(m, d) for m in ['L', 'N', 'F'] for d in params['dates'][m]['RS']]
monkey, date = tasks[int(sys.argv[1])]
print(monkey, date)
rng = np.random.default_rng(0)


def layout_coords(layout):
    xy = np.full((64, 2), np.nan)
    for ch in range(64):
        i = np.argwhere(layout == ch)
        if len(i):
            xy[ch] = i[0]
    return xy


units = pd.read_pickle(f'{DF_FOLDER}/sua_prop_all/monkey{monkey}_all_arrays_date_{date}.pkl')
rows, plv_rows = [], []
for array in sorted(units['array'].unique()):
    ua = units[units['array'] == array]
    spike_block = load_block(monkey, array, type_rec='RS', type_sig='spikes_KS4_filtered', date=date, data_folder=DATA_FOLDER)
    rb_block = load_block(monkey, array, type_rec='RS', type_sig='RB', date=date, data_folder=DATA_FOLDER)
    if spike_block is None or rb_block is None:
        print(f'array {array}: files not loaded')
        continue
    phase = sig_block_to_arr(rb_block, 'RB_phase')
    env = sig_block_to_arr(rb_block, 'RB_envelope_norm')
    rbz = sig_block_to_arr(rb_block, 'RB_filtered_zsc')
    spikes = spike_block_to_arr(spike_block)
    T = min(phase.shape[1], spikes.shape[1])

    layout = np.array(params['layout'][f"{monkey}_{'even' if array % 2 == 0 else 'odd'}"])
    xy = layout_coords(layout)
    dist = SPACING_UM * np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    noisy = np.array([any(aux_RB_noise_prop(rbz[c], fs=1000)) for c in range(64)])
    med_env = np.median(env, axis=1)

    z = np.exp(1j * phase[:, :T:PLV_STEP_MS])
    plv = np.abs(z @ z.conj().T) / z.shape[1]
    i, j = np.triu_indices(64, 1)
    ok = ~noisy[i] & ~noisy[j] & np.isfinite(dist[i, j])
    plv_rows.append(pd.DataFrame({'monkey': monkey, 'date': date, 'array': array, 'dist_um': dist[i, j][ok], 'plv': plv[i, j][ok]}))

    win = np.arange(-STA_MS, STA_MS + 1)
    for _, u in ua.iterrows():
        sv = spikes[int(u['train_order']), :T].astype(int)
        idx = np.repeat(np.nonzero(sv)[0], sv[sv > 0])
        ch = int(u['channel_order'])
        r, phi, frr = np.full(64, np.nan), np.full(64, np.nan), np.full(64, np.nan)
        for c in np.where(~noisy)[0]:
            r[c], phi[c] = circular_avg(phase[c, idx], bins=30)
            hi = env[c, idx] >= med_env[c]
            frr[c] = hi.sum() / max((~hi).sum(), 1)
        neigh = np.where((dist[ch] > 0) & (dist[ch] < NEIGH_MAX_UM) & ~noisy)[0]
        sel = idx[(idx > STA_MS) & (idx < T - STA_MS)]
        if len(sel) > MAX_STA_SPIKES:
            sel = rng.choice(sel, MAX_STA_SPIKES, replace=False)
        seg = sel[:, None] + win
        rows.append({'monkey': monkey, 'date': date, 'array': array, 'cell_name': u['cell_name'], 'channel_order': ch,
                     'final_class': u['final_class'], 'n_spikes': len(idx), 'r_ch': r, 'phi_ch': phi, 'fr_ratio_ch': frr,
                     'dist_ch': dist[ch], 'neigh_ch': neigh,
                     'sta_own': rbz[ch][seg].mean(0) if len(sel) else np.full(len(win), np.nan),
                     'sta_neigh': rbz[neigh][:, seg].mean((0, 1)) if len(sel) and len(neigh) else np.full(len(win), np.nan)})
    print(f'array {array}: {len(ua)} units')

os.makedirs(f'{DF_FOLDER}/spike_leakage_RS', exist_ok=True)
out = f'{DF_FOLDER}/spike_leakage_RS/monkey{monkey}_date_{date}.pkl'
pd.to_pickle({'units': pd.DataFrame(rows), 'plv': pd.concat(plv_rows, ignore_index=True)}, out)
print('saved', out)
