### HISTOGRAMS OF THE RIPPLE-BAND ENVELOPE, UNSMOOTHED AND SMOOTHED (reviewer comment 1a) ###
#
# For each (monkey, date, V1 array) of the resting state: per channel and eye state, the histogram of
#   * the ripple-band envelope as stored in the dataset ('RB_envelope_norm': Hilbert envelope of the
#     80-150 Hz filtered LFP, in units of its SD, NOT low-passed), and
#   * the envelope actually thresholded by the detection (the same, low-passed at 40 Hz and divided by
#     its SD again, exactly as in ripple_prop() / ripple_robustness_spectra_RS.py).
# The unsmoothed envelope of band-limited Gaussian noise follows a Rayleigh distribution exactly, so it is the
# cleanest test of how much of the time above threshold is more than noise. Mean, SD and minimum of the
# stored envelope are saved as well, to check how it was normalised (a negative minimum would mean the mean
# was subtracted).
#
# Usage: python envelope_hist_RS.py $SLURM_ARRAY_TASK_ID      (72 tasks, same order as submit 28)
# Output: {DF_FOLDER}/ripple_robustness/envelope_hist/monkey{M}_date_{D}_array{A}.pkl
# Needs only the raw RB files and the EC/EO indicators; a few minutes per task.

import sys
import os
import pickle
import numpy as np
import yaml
import elephant

from functions_analysis import load_block, sig_block_to_arr, aux_RB_noise_prop, ensure_dir_exists
from ripple_robustness_spectra_RS import eyes_masks, ENV_BINS, LOWPASS_ENV, FS, DUAL_TH

with open('/CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds/params_analysis.yml') as f:
    params = yaml.safe_load(f)
DATA_FOLDER = params['data_folder']
MAIN_FOLDER = params['main_folder']
DF_FOLDER = '/CSNG/studekat/ripple_paper_clean_submit/dataframes_new_thresholds'
OUT_FOLDER = f'{DF_FOLDER}/ripple_robustness/envelope_hist'
THRESHOLDS = list(DUAL_TH) + [5.0]

combinations = [(m, d, a) for m in ['L', 'N', 'F'] for d in params['dates'][m]['RS']
                for a in range(1, 17) if params['areas'][m][a - 1] in ['V1', 'V2']]
print(f'{len(combinations)} (monkey, date, V1 array) combinations -> --array=0-{len(combinations) - 1}')
if len(sys.argv) < 2:
    sys.exit(0)
monkey, date, array = combinations[int(sys.argv[1])]
print(monkey, date, array)

RB_block = load_block(monkey, array, type_rec='RS', type_sig='RB', date=date, data_folder=DATA_FOLDER)
rb_sig = sig_block_to_arr(RB_block, 'RB_filtered_zsc')
env_raw = sig_block_to_arr(RB_block, 'RB_envelope_norm')
env_s = elephant.signal_processing.butter(env_raw, highpass_frequency=None, lowpass_frequency=LOWPASS_ENV, order=6,
                                          filter_function='sosfiltfilt', sampling_frequency=FS, axis=-1)
env_s = env_s / env_s.std(axis=1, keepdims=True)
rb_start = float(RB_block.segments[0].analogsignals[0].t_start.rescale('ms').magnitude)
n = env_raw.shape[1]
with open(f'{MAIN_FOLDER}/metadata/EC_EO_indicators/eyes_indic_monkey_{monkey}_RS_date_{date}_common_times.pkl', 'rb') as f:
    eyes = pickle.load(f)
ec, eo = eyes_masks(eyes, n, rb_start, params['times_all_arr'][monkey]['RS'][date][0])
bad = np.array([any(aux_RB_noise_prop(rb_sig[ch], fs=FS)) for ch in range(rb_sig.shape[0])])

res = {'meta': {'monkey': monkey, 'date': date, 'array': array}, 'bad_channel': bad, 'env_bins': ENV_BINS,
       'thresholds': THRESHOLDS, 'hist': {}, 'frac_above': {},
       'raw_min': env_raw.min(axis=1), 'raw_mean': env_raw.mean(axis=1), 'raw_std': env_raw.std(axis=1),
       'state_seconds': {'EC': ec.sum() / FS, 'EO': eo.sum() / FS}}
for kind, env in [('raw', env_raw), ('smoothed', env_s)]:
    res['hist'][kind], res['frac_above'][kind] = {}, {}
    for st, mask in [('EC', ec), ('EO', eo)]:
        H = np.zeros((env.shape[0], len(ENV_BINS) - 1), np.int64)
        F = {th: np.full(env.shape[0], np.nan) for th in THRESHOLDS}
        for ch in range(env.shape[0]):
            x = env[ch, mask]
            if x.size == 0:
                continue
            H[ch] = np.histogram(np.clip(x, ENV_BINS[0], ENV_BINS[-1] - 1e-9), ENV_BINS)[0]
            for th in THRESHOLDS:
                F[th][ch] = np.mean(x > th)
        res['hist'][kind][st] = H
        res['frac_above'][kind][st] = F

ensure_dir_exists(OUT_FOLDER)
out = f'{OUT_FOLDER}/monkey{monkey}_date_{date}_array{array}.pkl'
with open(out + '.tmp', 'wb') as f:
    pickle.dump(res, f)
os.replace(out + '.tmp', out)
print('saved', out, '| raw envelope min/mean/SD (median over channels): %.2f / %.2f / %.2f'
      % (np.median(res['raw_min']), np.median(res['raw_mean']), np.median(res['raw_std'])))
