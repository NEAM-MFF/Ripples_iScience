# Preprocessing SUA properties in NATIM files (mainly cell classification) -
# NEW FILTER VERSION.
#
# Mirrors SUA_RS_prop_pkl_create_new_filter.py's approach, applied to NATIM
# recordings. Same underlying issue: the old sua_prop_all_NATIM was built on
# the earlier "good units" file, and doesn't cover units the current
# filtering (spikes_filtered/..._spikes_KS4_filtered.nix) admits. This
# produces the new-filter equivalent under a separate DF_FOLDER root, rather
# than overwriting the old one.
#
# DEPENDS ON functions_analysis_new_filter.py, same as the RS script -
# specifically the load_block() branch for type_sig='spikes_KS4_filtered'.
# For type_rec='NATIM' that branch reads
# f'{data_folder}/macaque{monkey}_TVSD_{date}/spikes_filtered/macaque{monkey}_TVSD_{date}_Array{array}_spikes_KS4_filtered.nix'
# (NATIM recordings are stored under the "TVSD" folder/file naming, not
# "NATIM" - already handled inside load_block, nothing to do here beyond
# passing the right type_sig). Deploy functions_analysis_new_filter.py
# alongside this file in code_new_thresholds/ as functions_analysis.py.
#
# WHAT CHANGED VS. THE ORIGINAL SCRIPT
#   1. Spike loading swapped from load_block(type_sig='spikes_KS4') (old
#      good-units file) to load_block(type_sig='spikes_KS4_filtered').
#   2. The filtered files carry NO per-spike waveforms, so
#      `avg_waveform = np.mean(spike_train.waveforms, axis=0)` would raise on
#      None. The average waveform is instead read from the 'avg_wf'
#      annotation the filtering already computed, via the annot() helper
#      that converts the NIX 'NaN' string convention back to a real NaN -
#      same fix as the RS script.
#   3. train_order_original (position in the *unfiltered* file) captured
#      alongside train_order (position within *this* filtered file), for
#      traceability - same as the RS script.
#   4. monkey/date added to channel_prop. These were missing in the original
#      NATIM script even though ['monkey','date','array','cell_name'] is the
#      join key used elsewhere (e.g. SF8_cliques_space_NATIM_filtered,
#      graph_SUA_preprocess). Without them cell_name collides across
#      recordings once more than one date/monkey is concatenated.
#   5. params_analysis.yml read from code_new_thresholds/, DF_FOLDER points at
#      dataframes_new_thresholds/, under the SAME subfolder names
#      (sua_prop_NATIM/, sua_prop_all_NATIM/) the rest of the pipeline
#      expects (load_prop_df takes df_folder as an argument).
#   6. Fixed a pre-existing syntax bug in the OP-map read: the original had
#      f'{params['data_folder']}/metadata/...' - identical nested quotes
#      inside an f-string, which is invalid syntax before Python 3.12. Now
#      f"{params['data_folder']}/metadata/..." (outer double quotes). Left
#      the key itself (params['data_folder'], not natim_data_folder) as it
#      was, since OP maps apparently live under the general data root rather
#      than the NATIM-specific raw data root.
#   7. Everything else - RB/LFP signal loading, OP map lookup, phase-property
#      calculation, waveform/width/final-class classification - is
#      UNCHANGED, since none of it depends on which unit set is classified.

from functions_analysis import *
import pandas as pd
import numpy as np
import yaml
import pickle
import neo
import sys

import warnings
warnings.simplefilter(action='ignore', category=pd.errors.SettingWithCopyWarning)

##### PARAMETERS #####
with open("/CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds/params_analysis.yml") as f:
    params = yaml.safe_load(f)

DATA_FOLDER = params['natim_data_folder']
DATES = params['dates']
MAIN_FOLDER = params['main_folder']

DF_FOLDER = f'/CSNG/studekat/ripple_paper_clean_submit/dataframes_new_thresholds' ### NEW: separate root, see note 5 above

if len(sys.argv) < 2:
    print("Error: Missing SLURM_ARRAY_TASK_ID argument.")
    sys.exit(1)

task_id = int(sys.argv[1])  # SLURM_ARRAY_TASK_ID
monkeys = ['N', 'F']

N_dates = ['20220111_B1','20220111_B2','20220111_B3','20220111_B4','20220111_B5',
                '20220111_B6','20220111_B7','20220111_B8','20220111_B9','20220111_B10',
                '20220112_B1','20220112_B2','20220112_B3','20220112_B4','20220112_B5',
                '20220112_B6','20220112_B7','20220112_B8','20220112_B9','20220112_B10','20220112_B11',
                '20220113_B1','20220113_B2','20220113_B3','20220113_B4',
                '20220114_B1','20220114_B2','20220114_B3']  # 28 recordings
F_dates = ['20240112_B1','20240112_B2','20240112_B3','20240112_B4',
                   '20240115_B1','20240115_B2','20240115_B3','20240115_B4','20240115_B5',
                   '20240116_B1','20240116_B2','20240116_B3','20240116_B4','20240116_B5',
                   '20240118_B1','20240118_B2','20240118_B3'] # 17 recordings

pairs = [( 'N', d ) for d in N_dates] + [( 'F', d ) for d in F_dates]
monkey, date = pairs[task_id]
print(f"Running Spike prop. (new filter) for Monkey {monkey}, Date {date}.")

calculate_SUA_prop = True  # computationaly expensive, calculates all phase properties and saves pkl
calculate_other_prop = True  # modifies pkl by adding more properties

WIDTH_INTERVALS = params['width_intervals']
FINAL_CLASSES = params['final_classes']
PEAK_HEIGHT = params['first_peak_height']
# Per-width-class thresholds since the threshold revision: {'narrow': 1.0, 'medium': 1.2}
# (aux_add_final_classes also accepts a single number, the original behaviour).
print(f'First-peak-height thresholds (biphasic below / triphasic at or above): {PEAK_HEIGHT}')
SEL_TH = params['select_th'] 

##### HELPERS #####

def annot(st, key, default=np.nan):
    """NIX cannot store NaN, so it is written as the string 'NaN'."""
    v = st.annotations.get(key, default)
    if isinstance(v, str) and v.strip().lower() == 'nan':
        return np.nan
    return v


##### CALCULATING MAIN SUA PROPERTIES DATAFRAMES #####
if calculate_SUA_prop:
    print('Calculating SUA NATIM properties, main dataframes (new filter).')
    prop_list = []
    for array in range(1,17):
        print(array)
        try:
            try:
                spike_block = load_block(monkey,array,type_rec='NATIM',type_sig='spikes_KS4_filtered',date=date,data_folder=DATA_FOLDER)  # SUA, current filtering
                if spike_block is None:
                    raise FileNotFoundError('load_block returned None (see printed path above)')
                RB_block = load_block(monkey,array,type_rec='NATIM',type_sig='RB',date=date,data_folder=DATA_FOLDER)  # Ripple band
                LFP_block = load_block(monkey,array,type_rec='NATIM',type_sig='LFP',date=date,data_folder=DATA_FOLDER)  # LFP
                num_cells = len(spike_block.segments[0].spiketrains)
                start_t_spikes_ms = int(np.floor(np.float64(spike_block.segments[0].spiketrains[0].t_start.magnitude)*1000)) \
                    if num_cells > 0 else None
                start_t_RB_ms = int(np.floor(np.float64(RB_block.segments[0].analogsignals[0].t_start.magnitude)*1000))
                start_t_LFP_ms = int(np.floor(np.float64(LFP_block.segments[0].analogsignals[0].t_start.magnitude)*1000))
                print(f'Start t RB: {start_t_RB_ms}')
                print(f'Start t spikes: {start_t_spikes_ms}')
                print(f'Start t LFP: {start_t_LFP_ms}')
                if start_t_spikes_ms is not None and start_t_spikes_ms!=start_t_RB_ms:
                    print('Spikes and ripples do not have the same start time.')
            except Exception as e:
                print(f'Cannot read the spike file for date {date}, monkey {monkey}, array {array}. ({e})')
            try:
                df_OP = pd.read_csv(f"{params['data_folder']}/metadata/OP_maps_dataframes/{monkey}/OP_prop_OG_array{array}.csv")
            except Exception:
                print(f'Cannot read OP maps for date {date}, monkey {monkey}, array {array}.')

            for cell in range(num_cells):
                spike_train = spike_block.segments[0].spiketrains[cell]
                cell_name = spike_train.annotations['nix_name']
                electrode_ID = spike_train.annotations['Electrode_ID']

                ### channel prop - additional info for a channel, such as OP, bad channel ID, array and area
                channel_prop = {}
                channel_prop['cell_name'] = cell_name
                ### OP
                try:
                    ch_OP = df_OP[df_OP['Electrode_ID']==electrode_ID]
                    if ch_OP['selectivity_01'].values[0]>0.2 and ch_OP['num_f0_high_jump'].values[0]<3:
                        channel_prop['pref_OP'] = ch_OP['pref_OP'].values[0]
                        channel_prop['selectivity_OP_01'] = ch_OP['selectivity_01'].values[0]
                    else:
                        channel_prop['pref_OP'] = np.nan
                        channel_prop['selectivity_OP_01'] = ch_OP['selectivity_01'].values[0]
                except Exception:
                    channel_prop['pref_OP'] = np.nan
                    channel_prop['norm_selectivity_OP'] = np.nan
                ### channel order
                ch = aux_electrodeID_to_ch_order(monkey,DATES[monkey]['RS'][0],electrode_ID,array,data_folder=params['data_folder'],type_rec='NATIM')
                channel_prop['channel_order'] = ch
                ### array
                channel_prop['array'] = array
                ### area
                if monkey in ['N','F']:
                    name_area = 'Area'
                else:
                    name_area = 'cortical_area'
                ch_area = spike_train.annotations[name_area]
                channel_prop['area'] = ch_area
                channel_prop['train_order'] = cell # order within THIS (filtered) file
                channel_prop['train_order_original'] = int(annot(spike_train, 'train_order_original', -1))  # order in the unfiltered file, for traceability
                channel_prop['monkey'] = monkey  # NEW: needed for the ['monkey','date','array','cell_name'] join key used downstream
                channel_prop['date'] = date

                ### NEW: average waveform read from the filtering's own
                ### annotation, since filtered files carry no per-spike
                ### waveforms to average here
                avg_waveform = np.asarray(annot(spike_train, 'avg_wf'), dtype=float)
                channel_prop['avg_wf'] = avg_waveform

                rb_sig_arr = sig_block_to_arr(RB_block,'RB_filtered_zsc')
                LFP_sig_arr = sig_block_to_arr(LFP_block,'LFP_zsc')
                rb_phase_arr = sig_block_to_arr(RB_block,'RB_phase')
                rb_envelope_arr = sig_block_to_arr(RB_block,'RB_envelope_norm')
                rb_env_phase_arr = sig_block_to_arr(RB_block,'RB_envelope_phase')

                spike_arr = spike_block_to_arr(spike_block)

                rb_sig = rb_sig_arr[ch,:]
                LFP_sig = LFP_sig_arr[ch,:]
                rb_phase = rb_phase_arr[ch,:]
                rb_envelope = rb_envelope_arr[ch,:]
                rb_env_phase = rb_env_phase_arr[ch,:]

                spike_vector = spike_arr[cell,:]

                # whole rec. time properties
                prop_dict = spike_train_prop_vec(spike_vector,rb_sig,LFP_sig,rb_phase,rb_envelope,rb_env_phase,channel_prop=channel_prop,
                                                indicator=None,indicator_name=None) ### input already binned spikes
                prop_list.append(prop_dict)
        except Exception as e:
            print(f'For array {array}, the SUA properties were not calculated. ({e})')
    df_prop = pd.DataFrame(prop_list)
    ensure_dir_exists(f'{DF_FOLDER}/sua_prop_NATIM/')
    df_prop.to_pickle(f'{DF_FOLDER}/sua_prop_NATIM/monkey{monkey}_all_arrays_date_{date}.pkl')

##### ADDING OTHER SUA PROPERTIES TO DF #####
if calculate_other_prop:
    print('Calculating SUA NATIM properties - additional modification of main dataframes (new filter).')
    all_NATSTIM_dates = params['dates'][monkey]['NATIM']
    try:
        print(date)
        with open(f'{DF_FOLDER}/sua_prop_NATIM/monkey{monkey}_all_arrays_date_{date}.pkl', "rb") as file:
            df_sua = pickle.load(file)
        df_added = aux_add_waveform_prop(df_sua)
        df_added = aux_add_zscored_avg_waveform(df_added)
        df_added = df_added[df_added['channel_order']>-1] ### erasing not working arrays
        df_added = aux_add_width_classes(df_added,width_intervals=WIDTH_INTERVALS)
        df_added = aux_add_up_down_classes(df_added)
        df_added = aux_add_final_classes(df_added,final_classes=FINAL_CLASSES,peak_height_th=PEAK_HEIGHT)
        df_added = aux_add_selectivity(df_added,sel_th=SEL_TH)

        #### saving new dataframes with properties as pickle
        ensure_dir_exists(f'{DF_FOLDER}/sua_prop_all_NATIM/')
        df_added.to_pickle(f'{DF_FOLDER}/sua_prop_all_NATIM/monkey{monkey}_all_arrays_date_{date}.pkl')
        ### the copy warning is there only for the case of empty arrays, no worries about it
    except Exception as e:
        print(f'For date {date} the dataframe was not added. ({e})')
