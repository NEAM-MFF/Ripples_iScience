import os
import yaml
import neo
import pandas as pd

CODE_FOLDER = '/CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds'
DF_FOLDER = '/CSNG/studekat/ripple_paper_clean_submit/dataframes_human_new_thresholds'

with open(f'{CODE_FOLDER}/params_analysis.yml') as f:
    params = yaml.safe_load(f)
DATA_FOLDER = params['human_data_folder']
PATIENTS = ['Patient2', 'Patient3']   # Subject 1, Subject 2

rows = []
for patient in PATIENTS:
    for date in params['dates_human'][patient]:
        path = f'{DATA_FOLDER}/{patient}/spontaneous/LFP/{date}_LFP.nix'
        try:
            io = neo.NixIO(path, 'ro')
            sig = io.read_block().segments[0].analogsignals[0]
            dur_min = float((sig.t_stop - sig.t_start).rescale('s').magnitude) / 60
            io.close()
        except Exception as e:
            print(f'not read: {path} ({e})')
            dur_min = float('nan')
        rows.append({'patient': patient, 'recording': date,
                     'day': date.split('_spontaneous')[0],
                     'minutes': dur_min,
                     'has_units': os.path.exists(f'{DF_FOLDER}/sua_prop_all/{date}.pkl')})

df = pd.DataFrame(rows)
summary = df.groupby('patient').agg(recordings=('recording', 'nunique'),
                                    days=('day', 'nunique'),
                                    total_minutes=('minutes', 'sum'),
                                    recordings_with_units=('has_units', 'sum'),
                                    minutes_with_units=('minutes', lambda m: m[df.loc[m.index, 'has_units']].sum()))
pd.set_option('display.width', 200)
print(summary.round(1).to_string())
print('\nrecordings without units:')
print(df.loc[~df['has_units'], ['patient', 'recording', 'minutes']].round(2).to_string(index=False))
df.to_csv(f'{DF_FOLDER}/human_recording_durations.csv', index=False)
