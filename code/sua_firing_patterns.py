### FIRING PATTERNS OF SINGLE UNITS: AUTOCORRELOGRAMS AND ISI STATISTICS (RS, NATIM and HUMAN) ###
#
# One SLURM array task per (monkey, recording) or (patient, recording). For every unit of the unit
# table (sua_prop_all / sua_prop_all_NATIM / human sua_prop_all, i.e. the units and classes used in
# the paper) the spike times are read again from the filtered spike file (full 30 kHz precision, so
# the autocorrelograms are not limited by the 1 ms binning used elsewhere), and the following is
# stored per state:
#
#   RS:    All, EC, EO (eyes closed / open)
#   NATIM: All (whole block), FIX (fixation before the image sequence), STIM (image sequence),
#          ITI (inter-trial periods, at least ITI_TRIM_S after the last image)
#   HUMAN: All
#
#   * n_spikes, state duration, firing rate;
#   * narrow ACG: 0-50 ms in 0.5 ms bins, and wide ACG: 0-1000 ms in 5 ms bins, in Hz
#     (rate of spikes at lag tau around a reference spike; both directions averaged, reference
#     spikes restricted to the state, partner spikes any);
#   * log-ISI histogram (1 ms ... 30 s, 100 log bins), ISIs whose two spikes lie in the state;
#   * ISI statistics: CV, CV2 (Holt 1996), LV (Shinomoto 2003), LvR with R = 5 ms (Shinomoto 2009),
#     fraction of ISIs < 1.5 ms (refractory violations), mode of the log-ISI distribution;
#   * CellExplorer fit of the narrow ACG (Petersen et al. 2021, fit_ACG): tau_rise, tau_decay, tau_burst,
#     amplitudes, asymptote, refractory period and R^2 (units with >= MIN_SPIKES_FIT spikes in the state);
#   * burst measures: fraction of spikes in bursts (>= 2 spikes with ISIs <= 6 ms, and <= 10 ms),
#     fraction of spikes in "LTS-like" bursts (first ISI <= 5 ms preceded by >= 100 ms of silence),
#     mean number of spikes per burst (6 ms criterion).
#
# NATIM states FIX, STIM and ITI consist of many short windows (FIX: 200 ms per trial). For them
#   * the ACG counts only pairs of spikes in the SAME window and is corrected for the window edges:
#     ACG(tau) = pairs at lag tau / (reference spikes for which lag tau still lies inside their window);
#     bins where, on average, less than MIN_EXPOSURE of the bin is inside the window are NaN
#     (e.g. FIX lags beyond ~200 ms);
#   * ISIs and bursts are taken within a window only (an ISI never spans two windows);
#   * for FIX and STIM a shift predictor is stored as well ({state}_acg_narrow_shift / _wide_shift):
#     the same ACG computed between each window and the next one of the same kind (spike times
#     relative to the window start). It contains what is locked to the trial structure (stimulus-evoked
#     rate changes, 400 ms image cycle) and slow co-variation across trials, but not the spike-to-spike
#     clustering within a trial; ACG - shift predictor is the clustering beyond the stimulus locking;
#   * the trial-onset-aligned PSTH of every unit is stored ('psth', -0.5 ... 2 s, 10 ms bins) to check
#     the window definition (a visual response ~40-60 ms after onset means the onsets are image onsets).
# Window definition (TVSD paradigm: 300 ms fixation, then four images, 200 ms on + 200 ms grey):
#   trial onsets = Trial_start_absolute_s of the trial metadata (the same times as in Figure S8). If the
#   table lists every image (median interval < 1 s), onsets closer than NEW_TRIAL_GAP_S are grouped into
#   one trial. STIM = [first image onset, last image onset + SOA_S); FIX = the FIX_S before the first
#   image onset (as in Figure S8: 200 ms); ITI = from ITI_TRIM_S after the end of a trial to the next
#   FIX window, if at least MIN_ITI_S long.
#
# Simple ACG-derived indices (Royer burst index, ACG peak, Pearson autocorrelation, clustering) are
# computed in the notebooks panel_notebooks/SF5_unit_firing_patterns.ipynb and SF10_SF15_unit_firing_patterns_NATIM_HUMAN.ipynb from the stored ACGs, so they
# can be changed without rerunning this script.
#
# Usage:  python sua_firing_patterns.py RS    $SLURM_ARRAY_TASK_ID     (7 tasks)
#         python sua_firing_patterns.py NATIM $SLURM_ARRAY_TASK_ID     (45 tasks)
#         python sua_firing_patterns.py HUMAN $SLURM_ARRAY_TASK_ID     (185 tasks)
#         python sua_firing_patterns.py NATIM 0 check                  (NATIM: only print the trial table and the windows)
#         (the script prints the number of tasks for the condition)
# Output: {DF_FOLDER}/sua_firing_patterns_{RS|NATIM}/monkey{M}_date_{D}.pkl
#         {DF_FOLDER_HUMAN}/sua_firing_patterns_HUMAN/{date}.pkl
# Requires: SUA_RS_prop_pkl_create.py / SUA_NATIM_prop_pkl_create.py / SUA_HUMAN_prop_pkl_create.py outputs
#           (submit 08 / 17 / 25).
# The RS computation is unchanged from the version used for the RS figure.

import sys
import os
import pickle
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import curve_fit

from functions_analysis import load_block, load_block_human, first_peak_height_from_waveform

##### PARAMETERS #####
ACG_NARROW_EDGES = np.round(np.arange(0, 50.0001, 0.5), 3) / 1000      # s
ACG_WIDE_EDGES = np.round(np.arange(0, 1000.0001, 5), 3) / 1000        # s
ISI_LOG_EDGES = np.logspace(-3, np.log10(30), 101)                     # s
BURST_ISI_S = {'6ms': 0.006, '10ms': 0.010}
LTS_ISI_S = 0.005
LTS_SILENCE_S = 0.100
REFRAC_S = 0.0015
LVR_R_S = 0.005
MIN_SPIKES_FIT = 100
FIT_NAMES = ['tau_decay', 'tau_rise', 'decay_amp', 'rise_amp', 'asymptote_fit', 'refrac', 'tau_burst', 'burst_amp']

# NATIM trial structure
TRIAL_ONSET_COLS = ['Trial_start_absolute_s', 'Trial_start_s']        # first one present is used
SOA_S = 0.4              # image onset to next image onset (200 ms image + 200 ms grey)
N_IMG = 4                # images per trial (used if the table has one row per trial)
NEW_TRIAL_GAP_S = 0.6    # onsets closer than this belong to the same trial (table with one row per image)
FIX_S = 0.2              # fixation window before the first image (Figure S8: 200 ms before trial start)
MIN_FIX_S = 0.1          # shorter fixation windows (cut by a preceding trial) are dropped
ITI_TRIM_S = 0.5         # inter-trial windows start this long after the end of the image sequence
MIN_ITI_S = 1.0          # shorter inter-trial windows are dropped
SHIFT_STATES = ['FIX', 'STIM']
MIN_EXPOSURE = 0.25      # windowed ACG bins with less than this mean available fraction per reference spike -> NaN (noisy edge bins)
PSTH_EDGES = np.round(np.arange(-0.5, 2.0001, 0.01), 3)               # s, around the first image onset

##### PATHS #####
CODE_FOLDER = '/CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds'
with open(f'{CODE_FOLDER}/params_analysis.yml') as f:
    params = yaml.safe_load(f)
MAIN_FOLDER = params['main_folder']                  # EC/EO indicators
DF_FOLDER = '/CSNG/studekat/ripple_paper_clean_submit/dataframes_new_thresholds'
DF_FOLDER_HUMAN = '/CSNG/studekat/ripple_paper_clean_submit/dataframes_human_new_thresholds'

TYPE_REC = sys.argv[1]
assert TYPE_REC in ['RS', 'NATIM', 'HUMAN'], 'first argument: RS, NATIM or HUMAN'
CHECK_ONLY = len(sys.argv) > 3 and sys.argv[3] == 'check'
if TYPE_REC == 'HUMAN':
    DATA_FOLDER = params['human_data_folder']
    OUT_FOLDER = f'{DF_FOLDER_HUMAN}/sua_firing_patterns_HUMAN'
    # dict.fromkeys: one recording is listed twice for Patient2 in params_analysis.yml
    tasks = [(p, d) for p in ['Patient2', 'Patient3'] for d in dict.fromkeys(params['dates_human'][p])]
else:
    DATA_FOLDER = params['data_folder'] if TYPE_REC == 'RS' else params['natim_data_folder']
    UNIT_FOLDER = 'sua_prop_all' if TYPE_REC == 'RS' else 'sua_prop_all_NATIM'
    OUT_FOLDER = f'{DF_FOLDER}/sua_firing_patterns_{TYPE_REC}'
    tasks = [(m, d) for m in (['L', 'N', 'F'] if TYPE_REC == 'RS' else ['N', 'F']) for d in params['dates'][m][TYPE_REC]]
print(f'{len(tasks)} tasks for {TYPE_REC}')
if len(sys.argv) < 3:
    sys.exit(0)
monkey, date = tasks[int(sys.argv[2])]          # for HUMAN: monkey = patient
print(monkey, date)


##### FUNCTIONS #####
def acg_rate(t, ref, edges):
    """One-sided ACG in Hz: for reference spikes (mask ref), rate of other spikes at lag in each bin,
    forward and backward lags averaged."""
    counts = np.zeros(len(edges) - 1)
    n_ref = ref.sum()
    if n_ref == 0:
        return counts * np.nan
    maxlag = edges[-1]
    k = 1
    while k < len(t):
        d = t[k:] - t[:-k]
        within = d < maxlag
        if not within.any():
            break
        counts += np.histogram(d[within & ref[:-k]], edges)[0]      # forward from the reference spike
        counts += np.histogram(d[within & ref[k:]], edges)[0]       # backward from the reference spike
        k += 1
    return counts / (2 * n_ref * np.diff(edges))


def bin_exposure(rem, edges):
    """Sum over reference spikes of the fraction of each lag bin that lies within rem (the time available
    in the window in one direction): sum_i clip(rem_i - lo, 0, width) / width, via sorted cumulative sums."""
    rem = np.sort(np.asarray(rem, float))
    cum = np.r_[0, np.cumsum(rem)]

    def F(x):                                    # sum_i max(rem_i - x, 0)
        idx = np.searchsorted(rem, x, side='right')
        return (cum[-1] - cum[idx]) - x * (len(rem) - idx)
    Fe = F(edges)
    return (Fe[:-1] - Fe[1:]) / np.diff(edges)


def acg_windowed(t, seg, w0, w1, edges):
    """ACG in Hz from spikes t (sorted, all inside windows) with window index seg; only pairs within the
    same window, divided by the reference spikes for which the lag lies inside their window (edge-corrected)."""
    counts = np.zeros(len(edges) - 1)
    if len(t) < 2:
        return counts * np.nan
    maxlag = edges[-1]
    k = 1
    while k < len(t):
        d = t[k:] - t[:-k]
        within = d < maxlag
        if not within.any():
            break
        counts += np.histogram(d[within & (seg[k:] == seg[:-k])], edges)[0]
        k += 1
    expo = bin_exposure(w1[seg] - t, edges) + bin_exposure(t - w0[seg], edges)   # forward + backward
    out = np.full(len(counts), np.nan)
    ok = expo >= MIN_EXPOSURE * 2 * len(t)
    out[ok] = 2 * counts[ok] / (expo[ok] * np.diff(edges)[ok])
    return out


def acg_shift_predictor(t, seg, w0, w1, edges):
    """Shift predictor of acg_windowed: pairs between window k and window k+1, spike times relative to the
    window start, same edge correction (partner window length)."""
    counts = np.zeros(len(edges) - 1)
    n_w = len(w0)
    if len(t) < 2 or n_w < 2:
        return counts * np.nan
    maxlag = edges[-1]
    L = w1 - w0
    r = t - w0[seg]
    starts = np.searchsorted(seg, np.arange(n_w), side='left')
    ends = np.searchsorted(seg, np.arange(n_w), side='right')
    lags, rem_f, rem_b = [], [], []
    for k in range(n_w - 1):
        a = r[starts[k]:ends[k]]
        b = r[starts[k + 1]:ends[k + 1]]
        rem_f += [L[k + 1] - a, L[k] - b]
        rem_b += [a, b]
        if len(a) and len(b):
            dd = np.abs(np.subtract.outer(b, a)).ravel()
            lags.append(dd[dd < maxlag])
    if lags:
        counts = np.histogram(np.concatenate(lags), edges)[0].astype(float)
    n_ref = sum(len(x) for x in rem_b)
    if n_ref == 0:
        return counts * np.nan
    expo = bin_exposure(np.concatenate(rem_f), edges) + bin_exposure(np.concatenate(rem_b), edges)
    out = np.full(len(counts), np.nan)
    ok = expo >= MIN_EXPOSURE * 2 * n_ref
    out[ok] = 2 * counts[ok] / (expo[ok] * np.diff(edges)[ok])
    return out


NARROW_C_MS = (ACG_NARROW_EDGES[1:] + ACG_NARROW_EDGES[:-1]) / 2 * 1000


def acg_model(x, tau_decay, tau_rise, c, d, asymptote, refrac, tau_burst, burst_amp):
    """CellExplorer's ACG model (fit_ACG.m), x in ms."""
    x = x - refrac
    return np.maximum(c * (np.exp(-x / tau_decay) - d * np.exp(-x / tau_rise)) + burst_amp * np.exp(-x / tau_burst) + asymptote, 0)


def fit_acg(y):
    """Fit of the narrow ACG (Hz). Start values and bounds as in CellExplorer; asymptote and amplitude
    bounds are scaled up for units whose ACG exceeds 50 Hz."""
    out = dict.fromkeys(FIT_NAMES + ['fit_r2'], np.nan)
    if not np.isfinite(y).all() or y.max() <= 0:
        return out
    scale = max(1.0, y.max() / 50)
    p0 = [20, 1, 30 * scale, 2, 0.5 * scale, 5, 1.5, 2 * scale]
    lb = [1, 0.1, 0, 0, -30 * scale, 0, 0.1, 0]
    ub = [500, 50, 500 * scale, 15, 50 * scale, 20, 5, 100 * scale]
    try:
        p, _ = curve_fit(acg_model, NARROW_C_MS, y, p0=p0, bounds=(lb, ub), maxfev=20000, ftol=1e-6, xtol=1e-6)
    except Exception:
        return out
    out.update(dict(zip(FIT_NAMES, p)))
    out['fit_r2'] = 1 - np.sum((y - acg_model(NARROW_C_MS, *p)) ** 2) / np.sum((y - y.mean()) ** 2)
    return out


def isi_stats(t, in_state, seg=None):
    """ISI statistics from ISIs whose two spikes are in the state (and, if seg is given, in the same window)."""
    out = {}
    isi = np.diff(t)
    ok = in_state[:-1] & in_state[1:]
    if seg is not None:
        ok = ok & (seg[:-1] == seg[1:])
    d = isi[ok]
    out['n_isi'] = len(d)
    out['isi_hist'] = np.histogram(d, ISI_LOG_EDGES)[0]
    if len(d) < 3:
        for k in ['CV', 'CV2', 'LV', 'LvR', 'refrac_viol_frac', 'isi_mode_ms']:
            out[k] = np.nan
        return out
    out['CV'] = np.std(d) / np.mean(d)
    out['refrac_viol_frac'] = np.mean(d < REFRAC_S)
    h = out['isi_hist']
    centers = np.sqrt(ISI_LOG_EDGES[1:] * ISI_LOG_EDGES[:-1])
    hs = np.convolve(h, np.ones(5) / 5, mode='same')                   # light smoothing for the mode
    out['isi_mode_ms'] = centers[np.argmax(hs)] * 1000
    # consecutive ISI pairs (three spikes in the state)
    pair = ok[:-1] & ok[1:]
    d1, d2 = isi[:-1][pair], isi[1:][pair]
    if len(d1) < 2:
        out['CV2'] = out['LV'] = out['LvR'] = np.nan
        return out
    s = d1 + d2
    out['CV2'] = np.mean(2 * np.abs(d2 - d1) / s)
    out['LV'] = 3 * np.mean(((d1 - d2) / s) ** 2)
    out['LvR'] = 3 * np.mean((1 - 4 * d1 * d2 / s ** 2) * (1 + 4 * LVR_R_S / s))
    return out


def burst_stats(t, in_state, seg=None):
    """Burst measures; if seg is given, a burst ISI must lie within one window."""
    out = {}
    isi = np.diff(t)
    n = in_state.sum()
    same = (seg[:-1] == seg[1:]) & (seg[:-1] >= 0) if seg is not None else np.ones(len(isi), bool)
    for lab, th in BURST_ISI_S.items():
        short = (isi <= th) & same
        in_burst = np.zeros(len(t), bool)
        in_burst[:-1] |= short
        in_burst[1:] |= short
        out[f'burst_frac_{lab}'] = (in_burst & in_state).sum() / n if n else np.nan
        if lab == '6ms':
            # number of bursts = runs of consecutive short ISIs
            starts = short & ~np.r_[False, short[:-1]]
            n_bursts = (starts & in_state[:-1]).sum()
            out['spikes_per_burst_6ms'] = (in_burst & in_state).sum() / n_bursts if n_bursts else np.nan
            out['burst_rate_6ms'] = n_bursts
    # LTS-like: ISI <= 5 ms preceded by >= 100 ms silence
    pre = np.r_[np.inf, isi]
    onset = (pre[:-1] >= LTS_SILENCE_S) & (isi <= LTS_ISI_S)
    lts = np.zeros(len(t), bool)
    idx = np.where(onset)[0]
    for i in idx:
        j = i
        lts[j] = True
        while j < len(isi) and isi[j] <= LTS_ISI_S:
            lts[j + 1] = True
            j += 1
    out['lts_burst_frac'] = (lts & in_state).sum() / n if n else np.nan
    out['lts_bursts'] = (onset & in_state[:-1]).sum()
    return out


def natim_windows(monkey, date, t0, t1):
    """FIX / STIM / ITI windows [start, stop] (s, absolute clock of the trial table) and the trial onsets."""
    path = f'{DATA_FOLDER}/macaque{monkey}_TVSD_{date}/macaque{monkey}_TVSD_{date}_trial_metadata.csv'
    tr = pd.read_csv(path)
    col = next(c for c in TRIAL_ONSET_COLS if c in tr.columns)
    on = np.sort(tr[col].dropna().values.astype(float))
    gaps = np.diff(on)
    per_image = len(gaps) > 0 and np.median(gaps) < 1.0
    if per_image:
        new = np.r_[True, gaps > NEW_TRIAL_GAP_S]
        first = on[new]
        last = on[np.r_[new[1:], True]]
        end = last + SOA_S
    else:
        first = on
        end = on + N_IMG * SOA_S
    stim = np.c_[first, end]
    stim[:-1, 1] = np.minimum(stim[:-1, 1], stim[1:, 0])               # never overlap the next trial
    prev_end = np.r_[-np.inf, stim[:-1, 1]]
    fix = np.c_[np.maximum(first - FIX_S, prev_end), first]
    iti = np.c_[np.r_[t0, stim[:, 1] + ITI_TRIM_S], np.r_[first - FIX_S, t1]]
    W = {}
    for name, w, mn in [('FIX', fix, MIN_FIX_S), ('STIM', stim, 0.0), ('ITI', iti, MIN_ITI_S)]:
        w = w.copy()
        w[:, 0] = np.maximum(w[:, 0], t0)
        w[:, 1] = np.minimum(w[:, 1], t1)
        W[name] = w[(w[:, 1] - w[:, 0]) >= max(mn, 1e-9)]
    info = {'onset_column': col, 'rows': len(tr), 'rows_per_image': bool(per_image), 'n_trials': len(first),
            'median_onset_interval_s': float(np.median(gaps)) if len(gaps) else np.nan,
            'trials_in_recording': int(((first >= t0) & (first < t1)).sum())}
    for name, w in W.items():
        info[f'{name}_windows'] = len(w)
        info[f'{name}_total_s'] = float((w[:, 1] - w[:, 0]).sum())
        info[f'{name}_median_window_s'] = float(np.median(w[:, 1] - w[:, 0])) if len(w) else np.nan
    return W, first[(first >= t0) & (first < t1)], info, list(tr.columns)


def assign_windows(t, w):
    """Index of the window containing each spike (-1 if none). w sorted and non-overlapping."""
    if len(w) == 0:
        return np.full(len(t), -1)
    idx = np.searchsorted(w[:, 0], t, side='right') - 1
    ok = (idx >= 0) & (t < w[np.clip(idx, 0, None), 1])
    return np.where(ok, idx, -1)


def psth(t, onsets):
    counts = np.zeros(len(PSTH_EDGES) - 1)
    for o in onsets:
        lo, hi = np.searchsorted(t, [o + PSTH_EDGES[0], o + PSTH_EDGES[-1]])
        if hi > lo:
            counts += np.histogram(t[lo:hi] - o, PSTH_EDGES)[0]
    return counts / (max(len(onsets), 1) * np.diff(PSTH_EDGES))


def state_measures(row, p, t, in_state, dur, seg=None, w=None, shift=False):
    """Fills row with the measures of one state (prefix p). seg/w: windowed state (NATIM FIX/STIM/ITI)."""
    row[p + 'n_spikes'] = int(in_state.sum())
    row[p + 'duration_s'] = dur
    row[p + 'FR'] = in_state.sum() / dur if dur > 0 else np.nan
    if seg is None:
        acg_n = acg_rate(t, in_state, ACG_NARROW_EDGES)
        acg_w = acg_rate(t, in_state, ACG_WIDE_EDGES)
    else:
        ts, ss = t[in_state], seg[in_state]
        acg_n = acg_windowed(ts, ss, w[:, 0], w[:, 1], ACG_NARROW_EDGES)
        acg_w = acg_windowed(ts, ss, w[:, 0], w[:, 1], ACG_WIDE_EDGES)
        if shift:
            row[p + 'acg_narrow_shift'] = acg_shift_predictor(ts, ss, w[:, 0], w[:, 1], ACG_NARROW_EDGES).astype(np.float32)
            row[p + 'acg_wide_shift'] = acg_shift_predictor(ts, ss, w[:, 0], w[:, 1], ACG_WIDE_EDGES).astype(np.float32)
    row[p + 'acg_narrow'] = acg_n.astype(np.float32)
    fit = fit_acg(acg_n) if in_state.sum() >= MIN_SPIKES_FIT else dict.fromkeys(FIT_NAMES + ['fit_r2'], np.nan)
    for k, v in fit.items():
        row[p + k] = v
    row[p + 'acg_wide'] = acg_w.astype(np.float32)
    for k, v in isi_stats(t, in_state, seg).items():
        row[p + k] = v
    for k, v in burst_stats(t, in_state, seg).items():
        row[p + k] = v
    if dur > 0:
        row[p + 'burst_rate_6ms'] = row[p + 'burst_rate_6ms'] / dur      # bursts per s
        row[p + 'lts_burst_rate'] = row.pop(p + 'lts_bursts') / dur


##### UNITS AND STATES #####
if TYPE_REC == 'HUMAN':
    units = pd.read_pickle(f'{DF_FOLDER_HUMAN}/sua_prop_all/{date}.pkl')
    STATES = ['All']
    EC = None
    name_col = 'nix_name'
    keep_cols = [c for c in ['patient', 'channel_order', 'nix_name', 'train_order', 'train_order_original', 'new_electrode_ids',
                             'final_class', 'width_wf', 'width_wf_class', 'wf_direction', 'amp_wf', 'FR',
                             'ch_is_noisy_100Hz', 'ch_is_noisy_120Hz'] if c in units.columns]
    units = units.assign(array=0)                  # one spike file per recording
else:
    units = pd.read_pickle(f'{DF_FOLDER}/{UNIT_FOLDER}/monkey{monkey}_all_arrays_date_{date}.pkl')
    name_col = 'cell_name'
    if TYPE_REC == 'RS':
        with open(f'{MAIN_FOLDER}/metadata/EC_EO_indicators/eyes_indic_monkey_{monkey}_RS_date_{date}_common_times.pkl', 'rb') as f:
            eyes = pickle.load(f)
        EC = np.asarray(eyes['EC']) > 0
        STATES = ['All', 'EC', 'EO']
    else:
        EC = None
        STATES = ['All', 'FIX', 'STIM', 'ITI']
    keep_cols = [c for c in ['array', 'channel_order', 'area', 'cell_name', 'train_order', 'train_order_original', 'final_class',
                             'width_wf', 'width_wf_class', 'wf_direction', 'amp_wf', 'FR', 'ch_is_noisy_100Hz', 'ch_is_noisy_120Hz']
                 if c in units.columns]

rows = []
win_cache = {}
for array in sorted(units['array'].unique()):
    ua = units[units['array'] == array]
    if TYPE_REC == 'HUMAN':
        block = load_block_human(monkey, 'All', 'spikes_filtered', date, data_folder=DATA_FOLDER)
    else:
        block = load_block(monkey, array, type_rec=TYPE_REC, type_sig='spikes_KS4_filtered', date=date, data_folder=DATA_FOLDER)
    if block is None:
        print(f'array {array}: spike file not loaded')
        continue
    trains = block.segments[0].spiketrains
    for idx, u in ua.iterrows():
        st = trains[int(u['train_order'])]
        if name_col in u and st.annotations.get('nix_name') != u[name_col]:
            print(f"array {array} train {u['train_order']}: name mismatch {st.annotations.get('nix_name')} vs {u[name_col]}, skipped")
            continue
        t0 = float(st.t_start.rescale('s').magnitude)
        t1 = float(st.t_stop.rescale('s').magnitude)
        t = np.sort(st.times.rescale('s').magnitude.astype(float))
        row = {k: u[k] for k in keep_cols}
        if TYPE_REC == 'HUMAN':
            row.update({'patient': monkey, 'date': date, 'condition': TYPE_REC, 'area': 'V1'})
        else:
            row.update({'monkey': monkey, 'date': date, 'condition': TYPE_REC})
        if 'avg_wf_zscored' in units.columns:
            row['peak_height'] = first_peak_height_from_waveform(np.asarray(u['avg_wf_zscored'], float))
        if TYPE_REC == 'NATIM':
            key = (round(t0, 3), round(t1, 3))
            if key not in win_cache:
                win_cache[key] = natim_windows(monkey, date, t0, t1)
                W_, on_, info_, cols_ = win_cache[key]
                print(f'array {array}: trial table columns {cols_}')
                print(f'array {array}: spike train {t0:.2f}-{t1:.2f} s; windows {info_}')
                if CHECK_ONLY:
                    sys.exit(0)
            W, onsets, info, _ = win_cache[key]
            row['psth'] = psth(t, onsets).astype(np.float32)
            row['n_trials'] = len(onsets)
            row['trial_rows_per_image'] = info['rows_per_image']
        for state in STATES:
            p = f'{state}_'
            if state == 'All':
                state_measures(row, p, t, np.ones(len(t), bool), t1 - t0)
            elif state in ['EC', 'EO']:
                # same convention as spike_train_prop_vec: indicator index = ms since the spike train start
                n_ms = min(len(EC), int(np.floor((t1 - t0) * 1000)))
                ind = EC[:n_ms] if state == 'EC' else ~EC[:n_ms]
                ms = np.floor((t - t0) * 1000).astype(int)
                valid = (ms >= 0) & (ms < n_ms)
                in_state = np.zeros(len(t), bool)
                in_state[valid] = ind[ms[valid]]
                state_measures(row, p, t, in_state, ind.sum() / 1000)
            else:
                w = W[state]
                seg = assign_windows(t, w)
                state_measures(row, p, t, seg >= 0, float((w[:, 1] - w[:, 0]).sum()), seg=seg, w=w,
                               shift=state in SHIFT_STATES)
                row[p + 'n_windows'] = len(w)
        rows.append(row)
    print(f'array {array}: {len(ua)} units')

df = pd.DataFrame(rows)
# bin edges and parameters are the constants at the top of this file (repeated in the notebooks)
os.makedirs(OUT_FOLDER, exist_ok=True)
out_path = f'{OUT_FOLDER}/{date}.pkl' if TYPE_REC == 'HUMAN' else f'{OUT_FOLDER}/monkey{monkey}_date_{date}.pkl'
df.to_pickle(out_path)
print(f'saved {len(df)} units to {out_path}')
