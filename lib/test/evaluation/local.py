from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()

    # Set your local paths here.

    settings.davis_dir = ''
    settings.got10k_lmdb_path = '<DATASET_ROOT>/got10k_lmdb'
    settings.got10k_path = '<DATASET_ROOT>/got10k'
    settings.got_packed_results_path = ''
    settings.got_reports_path = ''
    settings.lasot_extension_subset_path = '<DATASET_ROOT>/lasot_extension_subset'
    settings.lasot_lmdb_path = '<DATASET_ROOT>/lasot_lmdb'
    settings.lasot_path = '<DATASET_ROOT>/lasot'
    settings.lasotlang_path = '<DATASET_ROOT>/lasot'
    settings.network_path = '<PROJECT_ROOT>/test/networks'    # Where tracking networks are stored.
    settings.nfs_path = '<DATASET_ROOT>/nfs'
    settings.otb_path = '<DATASET_ROOT>/OTB2015'
    settings.otblang_path = '<DATASET_ROOT>/otb_lang'
    settings.prj_dir = '<PROJECT_ROOT>'
    settings.result_plot_path = '<PROJECT_ROOT>/test/result_plots'
    settings.results_path = '<PROJECT_ROOT>/test/tracking_results'    # Where to store tracking results
    settings.save_dir = '<PROJECT_ROOT>'
    settings.segmentation_path = '<PROJECT_ROOT>/test/segmentation_results'
    settings.tc128_path = '<DATASET_ROOT>/TC128'
    settings.tn_packed_results_path = ''
    settings.tnl2k_path = '<DATASET_ROOT>/tnl2k/test'
    settings.tpl_path = ''
    settings.trackingnet_path = '<DATASET_ROOT>/trackingnet'
    settings.uav_path = '<DATASET_ROOT>/UAV123'
    settings.vot_path = '<DATASET_ROOT>/VOT2019'
    settings.youtubevos_dir = ''

    return settings

