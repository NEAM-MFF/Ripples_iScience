### Ripple robustness (reviewer comment 1a), RS: spectra and threshold distributions ###
#
# One SLURM array task per (monkey, date, V1/V2 array). For every channel of the array:
#
#   1. whole-recording power spectrum of the LFP, eyes closed (EC) and eyes open (EO) separately
#      (1 s Hann windows lying fully in one state, 1 Hz resolution, 0-300 Hz);
#   2. distribution of the normalised ripple-band envelope (the signal that is thresholded in the
#      detection: RB envelope, 40 Hz low-pass, in units of its SD), EC and EO;
#   3. LFP spectra around detected events (centred on the envelope peak; +-64 ms and +-250 ms Hann
#      windows) per duration bin, and around random times of the same state that are >= 250 ms away
#      from any detected event (baseline); per-event peak frequency of the event/baseline ratio;
#   4. delta-trough- and delta-peak-triggered LFP spectra (+-250 ms) during EC, delta = LFP
#      low-passed below 4 Hz as in Figure 1, triggers = extrema beyond 1 SD of delta;
#   5. wavelet spectrograms (+-250 ms, 20-250 Hz, same Morlet wavelet as Fig. 1D) around short
#      (<40 ms) and long (>=40 ms) events, delta troughs/peaks and the random baseline times.
#      These are summed over the array's good channels (to keep the output small).
#
# Events come from the detection run WITHOUT a minimum duration (submit 27, folder ..._min_dur_0),
# so any minimum can be applied afterwards: keeping events >= X ms of this run gives exactly the
# events of a detection with minimum X (the minimum only removes whole events).
#
# Noisy channels are flagged with the same 100/120 Hz criterion as the detection (aux_RB_noise_prop)
# and kept in the per-channel outputs with their flag; they are left out of the wavelet sums.
#
# Output: {DF_FOLDER}/ripple_robustness/th__25_35/monkey{M}_date_{D}_array{A}.pkl
# Usage:  python ripple_robustness_spectra_RS.py $SLURM_ARRAY_TASK_ID   (prints the number of tasks)
# Requires: 27_RS_detect_ripples_min_dur_0.sh finished.

import sys
import pickle
import numpy as np
import pandas as pd
import yaml
import pywt
from scipy.signal import find_peaks
from scipy.signal.windows import hann

##### PARAMETERS #####
FS = 1000
NFFT = 1000                      # zero-padded FFT length -> 1 Hz frequency grid
F_MAX = 300
FREQS = np.fft.rfftfreq(NFFT, 1 / FS)
F_KEEP = FREQS <= F_MAX
DUAL_TH = [2.5, 3.5]
LOWPASS_ENV = 40                 # Hz, envelope low-pass as in the detection
MIN_DUR_DETECTION_MS = 0         # events from the detection without minimum duration
HALF_WINS = {'64ms': 64, '250ms': 250}
DUR_BINS = [0, 15, 25, 40, 60, 100, np.inf]   # ms; bin k = DUR_BINS[k] <= duration < DUR_BINS[k+1]
SHORT_LONG_MS = 40               # split for the wavelet spectrograms
ENV_BINS = np.round(np.arange(0, 20.0001, 0.05), 2)   # envelope histogram, SD units (values >20 go to the last bin)
N_RANDOM = 1000                  # random baseline times per channel and state
RANDOM_EXCLUSION_MS = 250        # baseline times at least this far from any detected event
DELTA_LOWPASS = 4                # Hz, as delta in Figure 1
DELTA_TH_SD = 1.0                # delta troughs/peaks beyond this many SD of delta (during EC)
DELTA_MIN_DIST_MS = 250
WAV_FREQS = np.round(np.logspace(np.log10(20), np.log10(250), 60), 2)
WAV_SCALES = FS / WAV_FREQS      # cmor1.5-1.0 has centre frequency 1 -> f = FS / scale
WAVELET = 'cmor1.5-1.0'
WAV_HALF = 250                   # ms kept around the trigger
WAV_PAD = 250                    # extra ms on each side for the transform (edge effects)
WAV_STEP = 2                     # keep every 2nd ms
MARGIN = WAV_HALF + WAV_PAD      # triggers closer than this to the recording edges are skipped
CHUNK = 250


##### HELPERS (pure numpy, testable without the data) #####

def eyes_masks(eyes_dict, n, start_rec_ms, common_start_ms):
    """EC/EO boolean masks in the sample index of the loaded array, shifted exactly as in ripple_prop()."""
    ec = np.asarray(eyes_dict['EC']).astype(bool)
    eo = np.asarray(eyes_dict['EO']).astype(bool)
    diff = common_start_ms - start_rec_ms
    if diff > 0:
        ec = np.r_[np.zeros(int(diff), bool), ec]
        eo = np.r_[np.zeros(int(diff), bool), eo]
    out = []
    for m in (ec, eo):
        m = m[:n]
        if m.size < n:
            m = np.r_[m, np.zeros(n - m.size, bool)]
        out.append(m)
    return out[0], out[1]


def seg_psd(x, centers, half):
    """One-sided PSD (Hann window, zero-padded to NFFT) of segments x[c-half:c+half]; rows = segments."""
    w = hann(2 * half, sym=False)
    norm = FS * np.sum(w ** 2)
    out = []
    for i in range(0, len(centers), CHUNK):
        c = np.asarray(centers[i:i + CHUNK])
        X = x[c[:, None] + np.arange(-half, half)] * w
        P = np.abs(np.fft.rfft(X, n=NFFT, axis=1)) ** 2 / norm
        P[:, 1:-1] *= 2
        out.append(P[:, F_KEEP])
    return np.vstack(out) if out else np.zeros((0, F_KEEP.sum()))


def seg_wavelet_sum(x, centers):
    """Sum over triggers of |CWT| (WAV_FREQS x time), +-WAV_HALF ms around each trigger, every WAV_STEP ms."""
    total = np.zeros((len(WAV_FREQS), len(range(0, 2 * WAV_HALF, WAV_STEP))))
    for i in range(0, len(centers), CHUNK):
        c = np.asarray(centers[i:i + CHUNK])
        X = x[c[:, None] + np.arange(-MARGIN, MARGIN)]
        coef, _ = pywt.cwt(X, WAV_SCALES, WAVELET, sampling_period=1 / FS, method='fft', axis=-1)
        A = np.abs(coef[:, :, WAV_PAD:WAV_PAD + 2 * WAV_HALF:WAV_STEP])   # (freq, trigger, time)
        total += A.sum(axis=1)
    return total


def whole_recording_psd(x, state_mask, win=1000):
    """Mean PSD over non-overlapping 1 s windows lying fully in the state."""
    starts = np.arange(0, x.size - win + 1, win)
    if starts.size == 0:
        return np.full(F_KEEP.sum(), np.nan), 0
    cs = np.r_[0, np.cumsum(state_mask.astype(int))]
    full = (cs[starts + win] - cs[starts]) == win
    centers = starts[full] + win // 2
    if centers.size == 0:
        return np.full(F_KEEP.sum(), np.nan), 0
    return seg_psd(x, centers, win // 2).mean(axis=0), int(centers.size)


def valid_centers(c, n):
    c = np.asarray(c, dtype=int)
    return c[(c >= MARGIN) & (c < n - MARGIN)]


def random_centers(state_mask, near_event, n, rng):
    cand = np.where(state_mask & ~near_event)[0]
    cand = cand[(cand >= MARGIN) & (cand < n - MARGIN)]
    if cand.size == 0:
        return cand
    return np.sort(rng.choice(cand, size=min(N_RANDOM, cand.size), replace=False))


def analyse_array(lfp, rb_env, ec, eo, events, bad_channel, meta, seed=0):
    """
    lfp, rb_env : (n_channels, n) z-scored LFP and normalised RB envelope (40 Hz low-passed, SD units),
                  aligned in time (same sample index as the event times).
    ec, eo      : boolean masks (n,)
    events      : DataFrame with channel_0_63, envelope_peak_time_ms, start_time_ms, stop_time_ms,
                  duration_ms, amplitude (times in samples of this array, 1 kHz)
    bad_channel : boolean (n_channels,)
    """
    n_ch, n = lfp.shape
    rng = np.random.default_rng(seed)
    n_f = int(F_KEEP.sum())
    n_bins = len(DUR_BINS) - 1
    states = {'EC': ec, 'EO': eo}
    n_wt = len(range(0, 2 * WAV_HALF, WAV_STEP))

    res = {'meta': dict(meta), 'freqs': FREQS[F_KEEP], 'dur_bins': DUR_BINS, 'env_bins': ENV_BINS,
           'wav_freqs': WAV_FREQS, 'wav_times_ms': np.arange(-WAV_HALF, WAV_HALF, WAV_STEP),
           'bad_channel': np.asarray(bad_channel, bool),
           'state_seconds': {s: float(m.sum()) / FS for s, m in states.items()}}
    res['psd_rec'] = {s: np.full((n_ch, n_f), np.nan) for s in states}
    res['psd_rec_nwin'] = {s: np.zeros(n_ch, int) for s in states}
    res['env_hist'] = {s: np.zeros((n_ch, len(ENV_BINS) - 1), int) for s in states}
    res['env_frac_above'] = {s: {th: np.full(n_ch, np.nan) for th in DUAL_TH} for s in states}
    res['event_psd_sum'] = {w: {s: np.zeros((n_ch, n_bins, n_f)) for s in states} for w in HALF_WINS}
    res['event_count'] = {s: np.zeros((n_ch, n_bins), int) for s in states}
    res['random_psd_mean'] = {w: {s: np.full((n_ch, n_f), np.nan) for s in states} for w in HALF_WINS}
    res['random_count'] = {s: np.zeros(n_ch, int) for s in states}
    res['delta_psd_sum'] = {k: np.zeros((n_ch, n_f)) for k in ['trough', 'peak']}
    res['delta_count'] = {k: np.zeros(n_ch, int) for k in ['trough', 'peak']}
    wav_keys = ['random_EC', 'random_EO', 'short_EC', 'long_EC', 'short_EO', 'long_EO', 'delta_trough', 'delta_peak']
    res['wav_sum'] = {k: np.zeros((len(WAV_FREQS), n_wt)) for k in wav_keys}
    res['wav_count'] = {k: 0 for k in wav_keys}
    event_rows = []

    f = FREQS[F_KEEP]
    band_peak = (f >= 60) & (f <= 250)
    band_rip = (f >= 80) & (f <= 150)

    for ch in range(n_ch):
        x = lfp[ch]
        good = not res['bad_channel'][ch]
        ev = events[events['channel_0_63'] == ch]
        centers = ev['envelope_peak_time_ms'].to_numpy().astype(int)

        # samples within RANDOM_EXCLUSION_MS of any detected event (any duration)
        near = np.zeros(n + 1, int)
        a = np.clip(ev['start_time_ms'].to_numpy().astype(int) - RANDOM_EXCLUSION_MS, 0, n)
        b = np.clip(ev['stop_time_ms'].to_numpy().astype(int) + RANDOM_EXCLUSION_MS, 0, n)
        np.add.at(near, a, 1)
        np.add.at(near, b, -1)
        near_event = np.cumsum(near)[:n] > 0

        for s, m in states.items():
            # 1. whole recording
            res['psd_rec'][s][ch], res['psd_rec_nwin'][s][ch] = whole_recording_psd(x, m)
            # 2. envelope distribution
            e = np.clip(rb_env[ch][m], 0, ENV_BINS[-1] - 1e-9)
            if e.size:
                res['env_hist'][s][ch] = np.histogram(e, ENV_BINS)[0]
                for th in DUAL_TH:
                    res['env_frac_above'][s][th][ch] = float(np.mean(rb_env[ch][m] > th))
            # 3a. random baseline
            rc = random_centers(m, near_event, n, rng)
            res['random_count'][s][ch] = rc.size
            if rc.size:
                for w, h in HALF_WINS.items():
                    res['random_psd_mean'][w][s][ch] = seg_psd(x, rc, h).mean(axis=0)
                if good:
                    res['wav_sum'][f'random_{s}'] += seg_wavelet_sum(x, rc)
                    res['wav_count'][f'random_{s}'] += rc.size
            # 3b. events in this state
            in_state = np.zeros(len(ev), bool)
            ok = (centers >= MARGIN) & (centers < n - MARGIN)
            in_state[ok] = m[centers[ok]]
            ev_s = ev[in_state]
            c_s = centers[in_state]
            if len(ev_s) == 0:
                continue
            dur = ev_s['duration_ms'].to_numpy()
            bins = np.clip(np.digitize(dur, DUR_BINS) - 1, 0, n_bins - 1)
            for w, h in HALF_WINS.items():
                P = seg_psd(x, c_s, h)
                for k in range(n_bins):
                    sel = bins == k
                    if sel.any():
                        res['event_psd_sum'][w][s][ch, k] += P[sel].sum(axis=0)
                if w == '64ms':
                    base = res['random_psd_mean'][w][s][ch]
                    with np.errstate(divide='ignore', invalid='ignore'):
                        rel = 10 * np.log10(P / base)
                    peak_f = f[band_peak][np.nanargmax(np.where(np.isfinite(rel[:, band_peak]), rel[:, band_peak], -np.inf), axis=1)] \
                        if np.isfinite(base).all() else np.full(len(P), np.nan)
                    rel_band = np.nanmean(rel[:, band_rip], axis=1) if np.isfinite(base).all() else np.full(len(P), np.nan)
            for k in range(n_bins):
                res['event_count'][s][ch, k] += int(np.sum(bins == k))
            if good:
                for grp, sel in [('short', dur < SHORT_LONG_MS), ('long', dur >= SHORT_LONG_MS)]:
                    if sel.any():
                        res['wav_sum'][f'{grp}_{s}'] += seg_wavelet_sum(x, c_s[sel])
                        res['wav_count'][f'{grp}_{s}'] += int(sel.sum())
            event_rows.append(pd.DataFrame({'channel_0_63': ch, 'state': s, 'duration_ms': dur,
                                            'amplitude': ev_s['amplitude'].to_numpy(),
                                            'peak_freq_rel_hz': peak_f, 'rel_power_80_150_db': rel_band,
                                            'bad_channel': not good}))

        # 4. delta troughs / peaks during EC
        d = delta_lowpass(x)
        sd = d[ec].std() if ec.any() else np.nan
        if np.isfinite(sd) and sd > 0:
            for key, sig in [('trough', -d), ('peak', d)]:
                pk, _ = find_peaks(sig, height=DELTA_TH_SD * sd, distance=DELTA_MIN_DIST_MS)
                pk = valid_centers(pk, n)
                pk = pk[ec[pk]]
                res['delta_count'][key][ch] = pk.size
                if pk.size:
                    res['delta_psd_sum'][key][ch] = seg_psd(x, pk, HALF_WINS['250ms']).sum(axis=0)
                    if good:
                        res['wav_sum'][f'delta_{key}'] += seg_wavelet_sum(x, pk)
                        res['wav_count'][f'delta_{key}'] += pk.size

    res['events'] = pd.concat(event_rows, ignore_index=True) if event_rows else pd.DataFrame()
    for k, v in meta.items():
        if len(res['events']):
            res['events'][k] = v
    return res


def delta_lowpass(x):
    """LFP low-passed below DELTA_LOWPASS Hz, as in delta_rb_env_dict_figure1.py."""
    import elephant
    return elephant.signal_processing.butter(x, highpass_frequency=0, lowpass_frequency=DELTA_LOWPASS, order=6,
                                             filter_function='sosfiltfilt', sampling_frequency=FS, axis=-1)


##### MAIN: one (monkey, date, array) #####
if __name__ == '__main__':
    from functions_analysis import load_block, sig_block_to_arr, aux_RB_noise_prop, ensure_dir_exists
    import elephant

    with open('/CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds/params_analysis.yml') as f:
        params = yaml.safe_load(f)
    DATA_FOLDER = params['data_folder']
    MAIN_FOLDER = params['main_folder']           # metadata (EC/EO indicators) is read from here
    DF_FOLDER = '/CSNG/studekat/ripple_paper_clean_submit/dataframes_new_thresholds'
    RIPPLE_FOLDER = f'{DF_FOLDER}/RS_ripples_lowpass_{LOWPASS_ENV}Hz_min_dur_{MIN_DUR_DETECTION_MS}'
    OUT_FOLDER = f'{DF_FOLDER}/ripple_robustness/th__{int(DUAL_TH[0]*10)}_{int(DUAL_TH[1]*10)}'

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
    rb_env = sig_block_to_arr(RB_block, 'RB_envelope_norm')
    rb_env = elephant.signal_processing.butter(rb_env, highpass_frequency=None, lowpass_frequency=LOWPASS_ENV, order=6,
                                               filter_function='sosfiltfilt', sampling_frequency=FS, axis=-1)
    rb_env = rb_env / rb_env.std(axis=1, keepdims=True)    # same normalisation as in ripple_prop()

    # event times are samples of the RB signal; align the LFP to it (normally identical start times)
    rb_start = float(RB_block.segments[0].analogsignals[0].t_start.rescale('ms').magnitude)
    lfp_start = float(LFP_block.segments[0].analogsignals[0].t_start.rescale('ms').magnitude)
    shift = int(round(lfp_start - rb_start))          # RB index i <-> LFP index i - shift
    n = rb_env.shape[1]
    i0 = max(0, shift)
    j0 = i0 - shift
    L = min(n - i0, lfp.shape[1] - j0)
    lfp_al = np.zeros((lfp.shape[0], n))
    lfp_al[:, i0:i0 + L] = lfp[:, j0:j0 + L]
    if shift != 0 or L != n:
        print(f'LFP/RB alignment: shift {shift} ms, overlap {L} of {n} samples.')

    with open(f'{MAIN_FOLDER}/metadata/EC_EO_indicators/eyes_indic_monkey_{monkey}_RS_date_{date}_common_times.pkl', 'rb') as f:
        eyes = pickle.load(f)
    ec, eo = eyes_masks(eyes, n, rb_start, params['times_all_arr'][monkey]['RS'][date][0])
    outside = np.ones(n, bool)
    outside[i0:i0 + L] = False                        # no LFP there: excluded from both states
    ec &= ~outside
    eo &= ~outside

    bad = np.array([any(aux_RB_noise_prop(rb_sig[ch], fs=FS)) for ch in range(rb_sig.shape[0])])
    events = pd.read_csv(f'{RIPPLE_FOLDER}/{monkey}/{date}/th__{int(DUAL_TH[0]*10)}_{int(DUAL_TH[1]*10)}_{monkey}_{date}_arr{array}_ripples.csv')

    res = analyse_array(lfp_al, rb_env, ec, eo, events, bad,
                        meta={'monkey': monkey, 'date': date, 'array': array, 'area': params['areas'][monkey][array - 1]},
                        seed=int(sys.argv[1]))
    ensure_dir_exists(OUT_FOLDER)
    out = f'{OUT_FOLDER}/monkey{monkey}_date_{date}_array{array}.pkl'
    with open(out + '.tmp', 'wb') as f:
        pickle.dump(res, f)
    import os
    os.replace(out + '.tmp', out)
    print('saved', out, '| events:', len(res['events']), '| bad channels:', int(bad.sum()))
