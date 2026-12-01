### Delta-trough-triggered spectra with a reference independent of the ripple detection (Figure S2F, G) ###
#
# Replaces the reference of the delta analysis in ripple_robustness_spectra_RS.py (submit 28). There, delta
# troughs/peaks were compared with random EC times drawn at least 250 ms away from any detected ripple-band
# crossing, i.e. with the quiet, crossing-free part of the recording, which biases the ratio upwards (most in the
# ripple band). Here the reference is random EC times drawn WITHOUT any exclusion around events, so neither
# the triggers nor the reference use the ripple detection.
#   - delta = z-scored LFP low-passed below 4 Hz (as in Figure 1 and submit 28)
#   - troughs / peaks: extrema beyond 1 SD of delta (SD over EC), >= 250 ms apart, kept if in EC
#   - per channel: summed LFP PSD (+-250 ms Hann) around troughs, peaks and N_RANDOM random EC times
#   - wavelet amplitude (cmor1.5-1.0, 60 log-spaced frequencies 20-250 Hz) summed over clean channels
# Same constants and helpers as submit 28.
#
# Also: a fully random reference for the event spectra (Figure S2B, C, E with an alternative normalisation):
# mean LFP PSD at N_RANDOM random times per channel and eye state (EC, EO), drawn WITHOUT exclusion, i.e.
# ripple times included, for every window used for the event spectra (half-widths in ALL_REF_HALF_MS: the
# per-bin windows of submit 33, +-64, +-100 and +-250 ms). Event spectra themselves come from submits 28/33.
#
# Output: {DF_FOLDER}/ripple_robustness/th__25_35/delta_unbiased/monkey{M}_date_{D}_array{A}.pkl
# Usage:  python ripple_delta_unbiased_RS.py $SLURM_ARRAY_TASK_ID     (no dependency on submits 27/28)

import sys
import os
import pickle
import numpy as np
import pandas as pd
import yaml
from scipy.signal import find_peaks

from ripple_robustness_spectra_RS import (FS, F_KEEP, FREQS, DUAL_TH, HALF_WINS, N_RANDOM, DELTA_TH_SD,
                                          DELTA_MIN_DIST_MS, WAV_FREQS, WAV_HALF, WAV_STEP, MARGIN,
                                          seg_psd, seg_wavelet_sum, valid_centers, eyes_masks, delta_lowpass)


ALL_REF_HALF_MS = [8, 20, 33, 50, 64, 80, 100, 150, 250]


def analyse_array_delta(lfp, ec, bad_channel, meta, seed=0, eo=None):
    n_ch, n = lfp.shape
    rng = np.random.default_rng(seed)
    n_f = int(F_KEEP.sum())
    h = HALF_WINS['250ms']
    keys = ['trough', 'peak', 'random']
    res = {'meta': dict(meta), 'freqs': FREQS[F_KEEP], 'bad_channel': np.asarray(bad_channel, bool),
           'wav_freqs': WAV_FREQS, 'wav_times_ms': np.arange(-WAV_HALF, WAV_HALF, WAV_STEP),
           'reference': 'random EC times, no exclusion around detected events',
           'psd_sum': {k: np.zeros((n_ch, n_f)) for k in keys},
           'count': {k: np.zeros(n_ch, int) for k in keys},
           'wav_sum': {k: np.zeros((len(WAV_FREQS), len(np.arange(-WAV_HALF, WAV_HALF, WAV_STEP)))) for k in keys},
           'wav_count': {k: 0 for k in keys}}
    res['delta_count'] = res['count']          # alias, same naming as submit 28
    res['all_ref_half_ms'] = ALL_REF_HALF_MS
    res['random_all_psd'] = {s: {h_: np.full((n_ch, n_f), np.nan) for h_ in ALL_REF_HALF_MS} for s in ['EC', 'EO']}
    res['random_all_count'] = {s: np.zeros(n_ch, int) for s in ['EC', 'EO']}
    rng_all = np.random.default_rng(seed + 100000)      # separate stream: delta results identical with or without this part
    cands = {}
    for s_, m_ in [('EC', ec), ('EO', eo)]:
        if m_ is None:
            continue
        c_ = np.where(m_)[0]
        cands[s_] = c_[(c_ >= MARGIN) & (c_ < n - MARGIN)]
    cand_all = np.where(ec)[0]
    cand_all = cand_all[(cand_all >= MARGIN) & (cand_all < n - MARGIN)]
    for ch in range(n_ch):
        x = lfp[ch]
        good = not res['bad_channel'][ch]
        trig = {}
        d = delta_lowpass(x)
        sd = d[ec].std() if ec.any() else np.nan
        if np.isfinite(sd) and sd > 0:
            for key, sig in [('trough', -d), ('peak', d)]:
                pk, _ = find_peaks(sig, height=DELTA_TH_SD * sd, distance=DELTA_MIN_DIST_MS)
                pk = valid_centers(pk, n)
                trig[key] = pk[ec[pk]]
        if cand_all.size:
            trig['random'] = np.sort(rng.choice(cand_all, size=min(N_RANDOM, cand_all.size), replace=False))
        for s_, c_ in cands.items():
            if c_.size:
                rc = np.sort(rng_all.choice(c_, size=min(N_RANDOM, c_.size), replace=False))
                res['random_all_count'][s_][ch] = rc.size
                for h_ in ALL_REF_HALF_MS:
                    res['random_all_psd'][s_][h_][ch] = seg_psd(x, rc, h_).mean(axis=0)
        for key, c in trig.items():
            res['count'][key][ch] = c.size
            if c.size:
                res['psd_sum'][key][ch] = seg_psd(x, c, h).sum(axis=0)
                if good:
                    res['wav_sum'][key] += seg_wavelet_sum(x, c)
                    res['wav_count'][key] += c.size
    return res


if __name__ == '__main__':
    from functions_analysis import load_block, sig_block_to_arr, aux_RB_noise_prop, ensure_dir_exists

    with open('/CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds/params_analysis.yml') as f:
        params = yaml.safe_load(f)
    DATA_FOLDER = params['data_folder']
    MAIN_FOLDER = params['main_folder']
    DF_FOLDER = '/CSNG/studekat/ripple_paper_clean_submit/dataframes_new_thresholds'
    OUT_FOLDER = f'{DF_FOLDER}/ripple_robustness/th__{int(DUAL_TH[0]*10)}_{int(DUAL_TH[1]*10)}/delta_unbiased'

    combinations = [(m, d, a) for m in ['L', 'N', 'F'] for d in params['dates'][m]['RS']
                    for a in range(1, 17) if params['areas'][m][a - 1] in ['V1', 'V2']]
    print(f'Total (monkey, date, V1 array) combinations: {len(combinations)} -> use --array=0-{len(combinations)-1}')
    if len(sys.argv) < 2:
        sys.exit('Missing SLURM_ARRAY_TASK_ID argument.')
    monkey, date, array = combinations[int(sys.argv[1])]
    print(f'Monkey {monkey}, date {date}, array {array}')

    LFP_block = load_block(monkey, array, type_rec='RS', type_sig='LFP', date=date, data_folder=DATA_FOLDER)
    RB_block = load_block(monkey, array, type_rec='RS', type_sig='RB', date=date, data_folder=DATA_FOLDER)
    lfp = sig_block_to_arr(LFP_block, 'LFP_zsc')
    rb_sig = sig_block_to_arr(RB_block, 'RB_filtered_zsc')

    # align the LFP to the RB sample index of the event times (as in submit 28)
    rb_start = float(RB_block.segments[0].analogsignals[0].t_start.rescale('ms').magnitude)
    lfp_start = float(LFP_block.segments[0].analogsignals[0].t_start.rescale('ms').magnitude)
    shift = int(round(lfp_start - rb_start))
    n = rb_sig.shape[1]
    i0 = max(0, shift)
    j0 = i0 - shift
    L = min(n - i0, lfp.shape[1] - j0)
    lfp_al = np.zeros((lfp.shape[0], n))
    lfp_al[:, i0:i0 + L] = lfp[:, j0:j0 + L]
    del lfp

    with open(f'{MAIN_FOLDER}/metadata/EC_EO_indicators/eyes_indic_monkey_{monkey}_RS_date_{date}_common_times.pkl', 'rb') as f:
        eyes = pickle.load(f)
    ec, eo = eyes_masks(eyes, n, rb_start, params['times_all_arr'][monkey]['RS'][date][0])
    outside = np.ones(n, bool)
    outside[i0:i0 + L] = False
    ec &= ~outside
    eo &= ~outside

    bad = np.array([any(aux_RB_noise_prop(rb_sig[ch], fs=FS)) for ch in range(rb_sig.shape[0])])
    del rb_sig
    res = analyse_array_delta(lfp_al, ec, bad, eo=eo,
                              meta={'monkey': monkey, 'date': date, 'array': array, 'area': params['areas'][monkey][array - 1]},
                              seed=int(sys.argv[1]))
    ensure_dir_exists(OUT_FOLDER)
    out = f'{OUT_FOLDER}/monkey{monkey}_date_{date}_array{array}.pkl'
    with open(out + '.tmp', 'wb') as f:
        pickle.dump(res, f)
    os.replace(out + '.tmp', out)
    print('saved', out, '| bad channels:', int(bad.sum()), '| troughs:', int(res['delta_count']['trough'].sum()))
