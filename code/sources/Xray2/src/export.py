from lib.fe55fit import dgauss


def save_csv(results, cfg, grade_res=None, ytransfer_res=None, morphology=None, eper_res=None):
    """Save histogram, fit curve, calibration results, grade decomposition, and morphology to CSV.

    Parameters
    ----------
    results : dict
        Analysis results from analyze_fe55
    cfg : DatasetConfig
        Dataset configuration
    grade_res : list, optional
        Grade decomposition results from decompose()
    ytransfer_res : dict, optional
        Y-transfer calibration results
    morphology : dict, optional
        Morphology data with keys:
        - 'single', '2-split', 'L-split', 'C-split', 'extended': count per grade
        - 'total_candidates': total number of candidates before filtering
        - 'total_identified': total number of identified clusters
    eper_res : dict, optional
        EPER CTI analysis results from analyze_eper() with keys:
        - 'cti', 'cti_err': CTI and uncertainty (fractional)
        - 'cti_ppm', 'cti_err_ppm': CTI in ppm
        - 'cte': Charge Transfer Efficiency
        - 'mu0': Reference flux at N=0
        - 'chi2_ndf': Fit quality
        - 'n_events', 'n_bins': Event counts
    """
    import numpy as np
    import csv
    
    # Unpack results
    fit = results['fit']
    xrays = results['xrays']
    gain = results['gain']
    eres = results['eres']
    opt = results['opt']
    cov = results['cov']
    cnt = results['cnt']
    ctr = results['ctr']
    msk = results['msk']
    
    m1, s1, a1, m2_fit, s2, a2 = opt
    err = np.sqrt(np.diag(cov))
    g_err = results['gain_err']
    e_err = results['eres_err']
    
    # Constants
    epsilon = results['epsilon']
    ka_ev = 5895
    kb_ev = 6490
    sigma_os = results['s_read'] * gain
    
    chi_val = fit['chi2']
    ndf_val = fit['ndf']
    
    yfit = dgauss(ctr[msk], *opt)
    
    # Noise components
    s_fano_e = results['s_fano']
    s_read_e = results['s_read']
    s_read1_e = results['s_read1']
    
    # CTI-induced broadening
    s_cti_e = np.nan
    cti_loss_e = np.nan
    
    if ytransfer_res is not None:
        slope_y = ytransfer_res.get('slope', None)
        N_fit = ytransfer_res.get('N_key_fit', None)
        
        if slope_y is not None and N_fit is not None and gain > 0:
            delta_adu = abs(slope_y) * N_fit
            delta_e = delta_adu / gain
            s_cti_e = delta_e / np.sqrt(12.0)
            cti_loss_e = delta_e / 2.0
    
    # Quadrature model
    s_det_e = np.sqrt(s_fano_e**2 + s_read_e**2)
    if np.isfinite(s_cti_e):
        s_model_e = np.sqrt(s_det_e**2 + s_cti_e**2)
    else:
        s_model_e = s_det_e
    
    s_meas_e = eres
    s_residual_e = np.sqrt(max(s_meas_e**2 - s_model_e**2, 0.0))
    
    # Kβ energy
    ka_keV = ka_ev / 1000.0
    kb_theo_keV = kb_ev / 1000.0
    Ebeta_meas_keV = results['kb_measured']
    Ebeta_err_keV = results['kb_err']
    
    ratio = results['kb_ratio']
    var_m1 = err[0]**2
    var_m2 = err[3]**2
    cov_m1m2 = cov[0, 3]
    dr_dm2 = 1.0 / m1
    dr_dm1 = -m2_fit / m1**2
    var_ratio = dr_dm2**2 * var_m2 + dr_dm1**2 * var_m1 + 2 * dr_dm2 * dr_dm1 * cov_m1m2
    ratio_err = np.sqrt(max(var_ratio, 0))
    
    # Residuals
    Ebeta_meas_eV = Ebeta_meas_keV * 1000
    Ebeta_err_eV = Ebeta_err_keV * 1000
    res_beta_eV = Ebeta_meas_eV - kb_ev
    DeltaE_meas_eV = Ebeta_meas_eV - ka_ev
    DeltaE_theo_eV = kb_ev - ka_ev
    res_DeltaE_eV = DeltaE_meas_eV - DeltaE_theo_eV
    
    z_beta = results['z_beta']
    z_DeltaE = results['z_delta']
    
    fwhm_ev = results['fwhm_ev']
    fwhm_err_ev = 2.355 * e_err * epsilon
    sigma2_e = s2 / gain
    sigma2_e_err = err[4] / gain
    
    csv_path = cfg.processed_path(f"{cfg.name}.csv")
    
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        
        # Histogram
        writer.writerow(["bin_center_ADU", "counts", "fit_counts"])
        for bc, c, y in zip(ctr[msk], cnt[msk], yfit):
            writer.writerow([bc, c, y])
        
        writer.writerow([])
        writer.writerow(["# Calibration Results"])
        writer.writerow(["epsilon_eV", epsilon])
        writer.writerow(["ka_energy_eV", ka_ev])
        writer.writerow(["reference_charge_e", ka_ev / epsilon])
        writer.writerow(["fit_statistic", "sum((counts-fit)^2/counts), counts>0; ndf=nonzero_bins-6"])
        
        # Core
        writer.writerow(["gain_ADU_per_e", gain])
        writer.writerow(["gain_err_ADU_per_e", g_err])
        writer.writerow(["resolution_e", eres])
        writer.writerow(["resolution_err_e", e_err])
        writer.writerow(["fwhm_eV", fwhm_ev])
        writer.writerow(["fwhm_err_eV", fwhm_err_ev])
        
        # Fit params
        writer.writerow(["ka_mean_ADU", m1])
        writer.writerow(["ka_sigma_ADU", s1])
        writer.writerow(["ka_amplitude", a1])
        writer.writerow(["kb_mean_ADU", m2_fit])
        writer.writerow(["kb_sigma_ADU", s2])
        writer.writerow(["kb_amplitude", a2])
        writer.writerow(["energy2_keV", Ebeta_meas_keV])
        writer.writerow(["energy2_err_keV", Ebeta_err_keV])
        writer.writerow(["sigma2_e", sigma2_e])
        writer.writerow(["sigma2_e_err", sigma2_e_err])
        
        # Chi-squared
        writer.writerow(["chisq", chi_val])
        writer.writerow(["ndf", ndf_val])
        writer.writerow(["chisq_ndf", chi_val/ndf_val if ndf_val else np.nan])
        
        # Noise components
        writer.writerow(["sigma_fano_e", s_fano_e])
        writer.writerow(["sigma_readout_e", s_read_e])
        writer.writerow(["sigma_readout_single_e", s_read1_e])
        writer.writerow(["sigma_cti_e", s_cti_e])
        writer.writerow(["sigma_residual_e", s_residual_e])
        
        # CTI metrics
        writer.writerow(["cti_charge_loss_e", cti_loss_e])
        writer.writerow(["cti_slope_adu_per_pix", 
                        ytransfer_res['slope'] if ytransfer_res else np.nan])
        writer.writerow(["cti_intercept_adu", 
                        ytransfer_res['intercept'] if ytransfer_res else np.nan])
        writer.writerow(["cti_fit_span_pix", 
                        ytransfer_res['N_key_fit'] if ytransfer_res else np.nan])
        
        # Cross-checks
        writer.writerow(["kb_ka_ratio", ratio])
        writer.writerow(["kb_ka_ratio_err", ratio_err])
        writer.writerow(["kb_ka_ratio_theo", kb_ev/ka_ev])
        writer.writerow(["kb_energy_keV", Ebeta_meas_keV])
        writer.writerow(["kb_energy_err_keV", Ebeta_err_keV])
        writer.writerow(["kb_energy_theo_keV", kb_theo_keV])
        writer.writerow(["kb_residual_eV", res_beta_eV])
        writer.writerow(["kb_residual_err_eV", Ebeta_err_eV])
        writer.writerow(["kb_residual_z", z_beta])
        writer.writerow(["deltaE_meas_eV", DeltaE_meas_eV])
        writer.writerow(["deltaE_err_eV", Ebeta_err_eV])
        writer.writerow(["deltaE_theo_eV", DeltaE_theo_eV])
        writer.writerow(["deltaE_residual_eV", res_DeltaE_eV])
        writer.writerow(["deltaE_residual_z", z_DeltaE])
        
        # Stats
        n_filt = results['n_filtered']
        n_tot = results['n_total']
        eff = n_filt/n_tot if n_tot else np.nan
        writer.writerow(["n_events_filtered", n_filt])
        writer.writerow(["n_events_total", n_tot])
        writer.writerow(["filter_efficiency", eff])
        
        # Grades
        if grade_res:
            writer.writerow([])
            writer.writerow(["# Grade Decomposition"])
            writer.writerow(["grade", "n", "npix", "gain", "sig_meas", 
                            "sig_fano", "sig_read_npx", "sig_read", "sig_read1", 
                            "sig_exp", "chi2"])
            for r in grade_res:
                writer.writerow([r['grade'], r['n'], r['npix'], 
                                r['gain'], r['sig_meas'], r['sig_fano'], 
                                r['sig_read_npx'], r['sig_read'], r['sig_read1'],
                                r['sig_exp'], r['chi2']])
        
        # Morphology (cluster grade counts)
        if morphology:
            writer.writerow([])
            writer.writerow(["# Morphology"])
            writer.writerow(["morph_single", morphology.get('single', 0)])
            writer.writerow(["morph_2split", morphology.get('2-split', 0)])
            writer.writerow(["morph_Lsplit", morphology.get('L-split', 0)])
            writer.writerow(["morph_Csplit", morphology.get('C-split', 0)])
            writer.writerow(["morph_extended", morphology.get('extended', 0)])
            writer.writerow(["morph_total_identified", morphology.get('total_identified', 0)])
            writer.writerow(["morph_n_files", morphology.get('n_files', 0)])
            writer.writerow(["morph_n_rows", morphology.get('n_rows', 0)])
            writer.writerow(["morph_normalized_rate", morphology.get('normalized_rate', 0.0)])
        
        # Y-transfer
        if ytransfer_res:
            writer.writerow([])
            writer.writerow(["# Y-Transfer Calibration"])
            writer.writerow(["slope", ytransfer_res['slope']])
            writer.writerow(["intercept", ytransfer_res['intercept']])
            writer.writerow([])

            ridge_x = ytransfer_res.get('ridge_x_roi', [])
            ridge_y = ytransfer_res.get('ridge_y_roi', [])

            writer.writerow(["ridge_x_roi", "ridge_y_roi"])
            for xi, yi in zip(ridge_x, ridge_y):
                writer.writerow([xi, yi])

        # EPER CTI Analysis
        if eper_res:
            writer.writerow([])
            writer.writerow(["# EPER CTI Analysis"])
            writer.writerow(["eper_cti_ppm", eper_res.get('cti_ppm', np.nan)])
            writer.writerow(["eper_cti_err_ppm", eper_res.get('cti_err_ppm', np.nan)])
            writer.writerow(["eper_cte", eper_res.get('cte', np.nan)])
            writer.writerow(["eper_mu0_adu", eper_res.get('mu0', np.nan)])
            writer.writerow(["eper_chi2_ndf", eper_res.get('chi2_ndf', np.nan)])
            writer.writerow(["eper_n_events", eper_res.get('n_events', 0)])
            writer.writerow(["eper_n_bins", eper_res.get('n_bins', 0)])
            writer.writerow(["eper_n_valid_bins", eper_res.get('n_valid_bins', 0)])
            y_range = eper_res.get('y_range')
            if y_range is not None:
                writer.writerow(["eper_y_range_min", y_range[0]])
                writer.writerow(["eper_y_range_max", y_range[1]])

            # Binned data table
            if eper_res.get('fit_success', False):
                writer.writerow([])
                writer.writerow(["# EPER Binned Data"])
                writer.writerow(["bin_center_N", "bin_median_adu", "bin_err_adu", "bin_count"])
                valid = eper_res.get('valid', [])
                centers = eper_res.get('bin_centers', [])
                means = eper_res.get('bin_means', [])
                errs = eper_res.get('bin_errs', [])
                counts = eper_res.get('bin_counts', [])
                for i, v in enumerate(valid):
                    if v:
                        writer.writerow([centers[i], means[i], errs[i], counts[i]])

    print(f"✅ CSV: {csv_path}")
    return csv_path
