### Ripple robustness (reviewer comment 1a), RS: event/random spectra by duration with other windows ###
#
# Companion to ripple_robustness_spectra_RS.py (submit 28), which uses a fixed +-64 ms Hann window for the
# spectra per duration bin. Here the same event/random spectra are recomputed with
#   '100ms' : a fixed +-100 ms Hann window (200 ms) for every duration bin;
#   'bin'   : a window twice the mean duration of the bin interval, i.e. half-width = bin midpoint
#             (BIN_HALF_MS; the open bin >= 100 ms uses 150 ms, i.e. as if the bin were 100-200 ms).
# The random baseline (same state, >= 250 ms from any event, same seed and draw order as submit 28) is
# computed with exactly the same window as the events it is compared with.
# Events: detection without minimum duration (submit 27), centred on the envelope peak, as in submit 28.
#
# Output: {DF_FOLDER}/ripple_robustness/th__25_35/windows/monkey{M}_date_{D}_array{A}.pkl
# Usage:  python ripple_spectra_windows_RS.py $SLURM_ARRAY_TASK_ID
# Requires: 27_RS_detect_ripples_min_dur_0.sh finished. Independent of submit 28 (can run in parallel).

import sys
import os
import pickle
import numpy as np
import pandas as pd
import yaml

from ripple_robustness_spectra_RS import (FS, F_KEEP, FREQS, DUAL_TH, DUR_BINS, LOWPASS_ENV, MIN_DUR_DETECTION_MS,
                                          MARGIN, RANDOM_EXCLUSION_MS, seg_psd, random_centers, eyes_masks)

WINDOWS_FIXED = {'100ms': 100}
BIN_HALF_MS = [8, 20, 33, 50, 80, 150]        # half-window per duration bin = mean duration of the bin interval
assert len(BIN_HALF_MS) == len(DUR_BINS) - 1


def analyse_array_windows(lfp, ec, eo, events, bad_channel, meta, seed=0):
    n_ch, n = lfp.shape
    rng = np.random.default_rng(seed)
    n_f = int(F_KEEP.sum())
    n_bins = len(DUR_BINS) - 1
    states = {'EC': ec, 'EO': eo}
    res = {'meta': dict(meta), 'freqs': FREQS[F_KEEP], 'dur_bins': DUR_BINS, 'bin_half_ms': BIN_HALF_MS,
           'fixed_half_ms': dict(WINDOWS_FIXED), 'bad_channel': np.asarray(bad_channel, bool)}
    res['event_count'] = {s: np.zeros((n_ch, n_bins), int) for s in states}
    res['event_psd_sum'] = {w: {s: np.zeros((n_ch, n_bins, n_f)) for s in states} for w in list(WINDOWS_FIXED) + ['bin']}
    res['random_psd_mean'] = {w: {s: np.full((n_ch, n_f), np.nan) for s in states} for w in WINDOWS_FIXED}
    res['random_psd_mean']['bin'] = {s: np.full((n_ch, n_bins, n_f), np.nan) for s in states}
    res['random_count'] = {s: np.zeros(n_ch, int) for s in states}

    for ch in range(n_ch):
        x = lfp[ch]
        ev = events[events['channel_0_63'] == ch]
        centers = ev['envelope_peak_time_ms'].to_numpy().astype(int)
        near = np.zeros(n + 1, int)
        a = np.clip(ev['start_time_ms'].to_numpy().astype(int) - RANDOM_EXCLUSION_MS, 0, n)
        b = np.clip(ev['stop_time_ms'].to_numpy().astype(int) + RANDOM_EXCLUSION_MS, 0, n)
        np.add.at(near, a, 1)
        np.add.at(near, b, -1)
        near_event = np.cumsum(near)[:n] > 0

        for s, m in states.items():
            # random baseline, one PSD per window size
            rc = random_centers(m, near_event, n, rng)
            res['random_count'][s][ch] = rc.size
            if rc.size:
                for w, h in WINDOWS_FIXED.items():
                    res['random_psd_mean'][w][s][ch] = seg_psd(x, rc, h).mean(axis=0)
                for k, h in enumerate(BIN_HALF_MS):
                    res['random_psd_mean']['bin'][s][ch, k] = seg_psd(x, rc, h).mean(axis=0)
            # events of this state
            in_state = np.zeros(len(ev), bool)
            ok = (centers >= MARGIN) & (centers < n - MARGIN)
            in_state[ok] = m[centers[ok]]
            c_s = centers[in_state]
            if c_s.size == 0:
                continue
            dur = ev[in_state]['duration_ms'].to_numpy()
            bins = np.clip(np.digitize(dur, DUR_BINS) - 1, 0, n_bins - 1)
            for k in range(n_bins):
                sel = bins == k
                res['event_count'][s][ch, k] += int(sel.sum())
                if not sel.any():
                    continue
                for w, h in WINDOWS_FIXED.items():
                    res['event_psd_sum'][w][s][ch, k] += seg_psd(x, c_s[sel], h).sum(axis=0)
                res['event_psd_sum']['bin'][s][ch, k] += seg_psd(x, c_s[sel], BIN_HALF_MS[k]).sum(axis=0)
    return res


if __name__ == '__main__':
    from functions_analysis import load_block, sig_block_to_arr, aux_RB_noise_prop, ensure_dir_exists

    with open('/CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds/params_analysis.yml') as f:
        params = yaml.safe_load(f)
    DATA_FOLDER = params['data_folder']
    MAIN_FOLDER = params['main_folder']
    DF_FOLDER = '/CSNG/studekat/ripple_paper_clean_submit/dataframes_new_thresholds'
    RIPPLE_FOLDER = f'{DF_FOLDER}/RS_ripples_lowpass_{LOWPASS_ENV}Hz_min_dur_{MIN_DUR_DETECTION_MS}'
    OUT_FOLDER = f'{DF_FOLDER}/ripple_robustness/th__{int(DUAL_TH[0]*10)}_{int(DUAL_TH[1]*10)}/windows'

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
    events = pd.read_csv(f'{RIPPLE_FOLDER}/{monkey}/{date}/th__{int(DUAL_TH[0]*10)}_{int(DUAL_TH[1]*10)}_{monkey}_{date}_arr{array}_ripples.csv')

    res = analyse_array_windows(lfp_al, ec, eo, events, bad,
                                meta={'monkey': monkey, 'date': date, 'array': array, 'area': params['areas'][monkey][array - 1]},
                                seed=int(sys.argv[1]))
    ensure_dir_exists(OUT_FOLDER)
    out = f'{OUT_FOLDER}/monkey{monkey}_date_{date}_array{array}.pkl'
    with open(out + '.tmp', 'wb') as f:
        pickle.dump(res, f)
    os.replace(out + '.tmp', out)
    print('saved', out, '| bad channels:', int(bad.sum()))
