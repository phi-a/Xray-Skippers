# Fit and Noise Decomposition Functions
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.special import erfc
import matplotlib.pyplot as plt

def gauss(x, mu, sigma, a):
    return a * np.exp(-(x - mu)**2 / (2 * sigma**2))

def dgauss(x, mu1, sigma1, a1, mu2, sigma2, a2):
    return (a1 * np.exp(-(x - mu1)**2 / (2 * sigma1**2)) +
            a2 * np.exp(-(x - mu2)**2 / (2 * sigma2**2)))

def dgauss_exptail(x, mu1, sigma1, a1, tau, f_tail, mu2, sigma2, a2):
    """Double Gaussian with Gaussian-convolved exponential tail on Kα peak.

    Parameters
    ----------
    mu1, sigma1, a1 : Kα peak position, width, amplitude
    tau : exponential tail decay constant (ADU, positive = tail extends left)
    f_tail : fraction of Kα amplitude in exponential tail (0-1)
    mu2, sigma2, a2 : Kβ peak position, width, amplitude

    The tail component is the analytic convolution of a Gaussian(mu, sigma)
    with a left-sided exponential decay exp(+x/tau), giving a smooth curve
    that naturally blends into the Gaussian peak with no discontinuity.
    """
    x = np.asarray(x, dtype=np.float64)
    tau = np.abs(tau)  # ensure positive

    # Kα Gaussian component
    ka_gauss = (1 - f_tail) * a1 * np.exp(-(x - mu1)**2 / (2 * sigma1**2))

    # Gaussian-convolved exponential tail (analytic form)
    # This is the convolution of Gauss(mu1, sigma1) with exp(+t/tau)*H(mu1-t)
    arg_exp = sigma1**2 / (2 * tau**2) - (x - mu1) / tau
    arg_erfc = sigma1 / (np.sqrt(2) * tau) - (x - mu1) / (np.sqrt(2) * sigma1)
    # Clip to avoid overflow in exp
    arg_exp = np.clip(arg_exp, None, 500)
    ka_tail = f_tail * a1 * 0.5 * np.exp(arg_exp) * erfc(arg_erfc)

    # Kβ peak (pure Gaussian)
    kb_gauss = a2 * np.exp(-(x - mu2)**2 / (2 * sigma2**2))

    return ka_gauss + ka_tail + kb_gauss

def fit_fe55(flux, bins=2000, roi=None, peak_height=0.10, prominence=150, use_exptail=False):
    """Fit Fe55 Ka/Kb peaks with automatic ROI detection.

    Parameters
    ----------
    flux : array, event flux values (ADU)
    bins : int, histogram bins
    roi : list, [min, max] flux range for fit
    peak_height : float, peak detection threshold
    prominence : float, peak prominence
    use_exptail : bool, use exponential tail model for Kα peak
    """
    cnt, bns = np.histogram(flux, bins=bins)
    ctr = (bns[:-1] + bns[1:]) / 2

    # ROI should be provided (no auto-detection in fit_fe55)
    if roi is None:
        raise ValueError("roi must be provided to fit_fe55()")

    roi_info = {}

    # Find peaks for initial guess
    pks, _ = find_peaks(cnt, height=cnt.max()*peak_height, prominence=prominence)

    if len(pks) >= 2:
        idx = np.argsort(cnt[pks])[-2:]
        p1, p2 = sorted(pks[idx])
        base_p0 = [ctr[p1], (ctr[p2]-ctr[p1])/10, cnt[p1],
                   ctr[p2], (ctr[p2]-ctr[p1])/10, cnt[p2]]
    else:
        pk = np.argmax(cnt)
        base_p0 = [ctr[pk], 4000, cnt[pk], ctr[pk]*1.1, 4000, cnt[pk]/3]

    msk = (ctr >= roi[0]) & (ctr <= roi[1])
    sig = np.sqrt(cnt[msk] + 1)

    if use_exptail:
        # Two-stage fit: first pure double-Gaussian on original ROI
        try:
            opt0, _ = curve_fit(dgauss, ctr[msk], cnt[msk], sigma=sig,
                                absolute_sigma=True, p0=base_p0, maxfev=20000)
            mu1_0, s1_0, a1_0, mu2_0, s2_0, a2_0 = opt0
        except Exception:
            mu1_0, s1_0, a1_0, mu2_0, s2_0, a2_0 = base_p0

        # Extend ROI left to capture the tail (10*sigma below Kα peak)
        roi_left_ext = mu1_0 - 10 * abs(s1_0)
        roi_left_ext = max(roi_left_ext, ctr.min())
        msk = (ctr >= roi_left_ext) & (ctr <= roi[1])
        sig = np.sqrt(cnt[msk] + 1)
        print(f"  Tail fit ROI extended: [{roi_left_ext:.0f}, {roi[1]:.0f}] ADU")

        # Seed tail fit from pure-Gaussian result
        # tau ~ sigma (characteristic tail length comparable to resolution)
        # f_tail ~ 10% (typical for CCD charge tailing)
        p0 = [mu1_0, s1_0, a1_0,
              s1_0,   # tau ~ sigma
              0.10,   # f_tail ~ 10%
              mu2_0, s2_0, a2_0]

        # Bounds: mu1, sigma1, a1, tau, f_tail, mu2, sigma2, a2
        bounds_lower = [mu1_0*0.98, s1_0*0.5, a1_0*0.5,
                        s1_0*0.1,   # tau > 0.1*sigma
                        0.01,       # f_tail > 1%
                        mu2_0*0.98, s2_0*0.5, a2_0*0.3]
        bounds_upper = [mu1_0*1.02, s1_0*2.0, a1_0*2.0,
                        s1_0*5.0,   # tau < 5*sigma
                        0.5,        # f_tail < 50%
                        mu2_0*1.02, s2_0*2.0, a2_0*2.0]

        opt, cov = curve_fit(dgauss_exptail, ctr[msk], cnt[msk], sigma=sig,
                             absolute_sigma=True, p0=p0,
                             bounds=(bounds_lower, bounds_upper),
                             maxfev=50000)

        yfit = dgauss_exptail(ctr[msk], *opt)
        fit_func = dgauss_exptail
    else:
        p0 = base_p0
        opt, cov = curve_fit(dgauss, ctr[msk], cnt[msk], sigma=sig,
                             absolute_sigma=True, p0=p0, maxfev=20000)
        yfit = dgauss(ctr[msk], *opt)
        fit_func = dgauss

    cnt_fit = cnt[msk]
    valid = cnt_fit > 0
    chi2 = np.sum(((cnt_fit[valid] - yfit[valid])**2) / cnt_fit[valid])
    ndf = valid.sum() - len(opt)

    return {'opt': opt, 'cov': cov, 'cnt': cnt, 'ctr': ctr, 'msk': msk,
            'chi2': chi2, 'ndf': ndf, 'roi': roi, 'roi_info': roi_info,
            'fit_func': fit_func, 'use_exptail': use_exptail}

def estimate_roi_from_fit(flux, bins=2000, peak_height=0.10, prominence=150, 
                          sigma_roi=4.0):
    """
    Estimate ROI by doing a quick pre-fit to get actual peak parameters.
    
    Parameters
    ----------
    flux : array, event flux values (ADU)
    bins : int, histogram bins
    peak_height : float, peak detection threshold
    prominence : float, peak prominence
    sigma_roi : float, number of fitted-sigma to extend beyond peaks
    
    Returns
    -------
    roi : list, [roi_min, roi_max] in ADU
    roi_info : dict, diagnostic information including fit parameters
    """
    # Create histogram
    cnt, bns = np.histogram(flux, bins=bins)
    ctr = (bns[:-1] + bns[1:]) / 2
    
    # Find peaks for initial guess
    pks, _ = find_peaks(cnt, height=cnt.max()*peak_height, prominence=prominence)
    
    if len(pks) == 0:
        print("Warning: No peaks detected, using full data range")
        return [flux.min(), flux.max()], {}
    
    # Set up initial guess for double Gaussian
    if len(pks) >= 2:
        idx = np.argsort(cnt[pks])[-2:]
        p1, p2 = sorted(pks[idx])
        p0 = [ctr[p1], (ctr[p2]-ctr[p1])/10, cnt[p1], 
              ctr[p2], (ctr[p2]-ctr[p1])/10, cnt[p2]]
    else:
        # Only one peak - estimate second
        pk = pks[0]
        p0 = [ctr[pk], 4000, cnt[pk], ctr[pk]*1.101, 4000, cnt[pk]/3]
    
    # Do a quick fit on the full range to get actual parameters
    try:
        sig = np.sqrt(cnt + 1)
        opt, cov = curve_fit(dgauss, ctr, cnt, sigma=sig, 
                            absolute_sigma=True, p0=p0, maxfev=20000)
        
        mu1, sigma1, a1, mu2, sigma2, a2 = opt
        
        # Use fitted sigmas to define ROI
        roi_min = mu1 - sigma_roi * sigma1
        roi_max = mu2 + sigma_roi * sigma2
        
        # Ensure bounds are within data range
        roi_min = max(roi_min, flux.min())
        roi_max = min(roi_max, flux.max())
        
        roi_info = {
            'mu1': mu1,
            'sigma1': sigma1,
            'a1': a1,
            'mu2': mu2,
            'sigma2': sigma2,
            'a2': a2,
            'sigma_roi': sigma_roi,
            'method': 'pre-fit'
        }
        
        print(f"Auto ROI from pre-fit: [{roi_min:.0f}, {roi_max:.0f}] ADU")
        print(f"  Kα: μ={mu1:.0f}, σ={sigma1:.0f} ADU")
        print(f"  Kβ: μ={mu2:.0f}, σ={sigma2:.0f} ADU")
        print(f"  Extension: ±{sigma_roi}σ")
        print(f"  Lower: {mu1:.0f} - {sigma_roi}×{sigma1:.0f} = {roi_min:.0f}")
        print(f"  Upper: {mu2:.0f} + {sigma_roi}×{sigma2:.0f} = {roi_max:.0f}")
        
        return [roi_min, roi_max], roi_info
        
    except Exception as e:
        print(f"Warning: Pre-fit failed ({e}), using peak-based estimate")
        # Fallback to simple peak-based method
        if len(pks) >= 2:
            p_alpha, p_beta = ctr[p1], ctr[p2]
            sigma_est = (p_beta - p_alpha) / 8
        else:
            p_alpha = ctr[pks[0]]
            p_beta = p_alpha * 1.101
            sigma_est = (p_beta - p_alpha) / 8
        
        roi_min = p_alpha - sigma_roi * sigma_est
        roi_max = p_beta + sigma_roi * sigma_est
        roi_min = max(roi_min, flux.min())
        roi_max = min(roi_max, flux.max())
        
        return [roi_min, roi_max], {'method': 'fallback'}

def analyze_fe55(pipe, cfg, sigma_os, roi, bins=None, peak_height=None,
                 prominence=None, show=False, use_exptail=False):
    """
    Complete Fe55 analysis: fit, noise decomposition, validation.
    
    Parameters
    ----------
    pipe : Pipeline with candidates
    cfg : DatasetConfig
    sigma_os : float, median overscan noise (ADU)
    roi : list, [min, max] flux range for fit (required)
    bins : int, histogram bins (default from cfg)
    peak_height : float, peak detection threshold for initial guess
    prominence : float, peak prominence for initial guess
    show : bool, display plot
    """
    # Extract from cfg
    ref_e = cfg.ref_e
    ka_ev = cfg.ka_ev
    kb_ev = cfg.kb_ev
    epsilon = cfg.epsilon
    fano = cfg.fano
    if not np.isclose(ref_e, ka_ev / epsilon, rtol=1e-6):
        raise ValueError("cfg.ref_e must equal cfg.ka_ev / cfg.epsilon")
    n_samp = cfg.nsamp
    xrays = pipe.filtered
    
    # Use cfg values if not provided
    if bins is None:
        bins = getattr(cfg, 'bins', 2000)
    if peak_height is None:
        peak_height = getattr(cfg, 'peak_height', 0.10)
    if prominence is None:
        prominence = getattr(cfg, 'prominence', 150)
    
    # Validate ROI
    if roi is None or len(roi) != 2:
        raise ValueError("roi must be a list [min, max] in ADU")
    
    print(f"\nUsing ROI: [{roi[0]:.0f}, {roi[1]:.0f}] ADU")
    
    # Fit with the provided ROI and peak detection parameters
    fit = fit_fe55(xrays['flux'], bins=bins, roi=roi,
                   peak_height=peak_height, prominence=prominence,
                   use_exptail=use_exptail)
    
    # Extract the ROI that was actually used (either provided or auto-detected)
    roi = fit['roi']
    
    opt, cov, cnt, ctr, msk = fit['opt'], fit['cov'], fit['cnt'], fit['ctr'], fit['msk']
    err = np.sqrt(np.diag(cov))

    # Extract parameters based on model type
    if use_exptail:
        m1, s1, a1, tau, f_tail, m2, s2, a2 = opt
    else:
        m1, s1, a1, m2, s2, a2 = opt
        tau, f_tail = None, None
    gain = m1 / ref_e
    g_err = err[0] / ref_e
    eres = s1 / gain
    
    # Resolution error propagation
    v_s = err[1]**2
    v_g = g_err**2
    cov_sg = cov[0,1] / ref_e
    v_e = (v_s / gain**2) + (s1**2 * v_g / gain**4) - (2 * s1 * cov_sg / gain**3)
    e_err = np.sqrt(abs(v_e))
    
    # Noise decomposition
    s_fano = np.sqrt(fano * ref_e)
    s_read = sigma_os / gain
    s_read1 = np.sqrt(n_samp) * s_read
    s_tot = np.sqrt(s_fano**2 + s_read**2)
    s_ux = np.sqrt(eres**2 - s_tot**2)
    
    # Binning quality
    bin_width_adu = (ctr[-1] - ctr[0]) / bins
    bin_width_e = bin_width_adu / gain
    bin_width_ev = bin_width_e * epsilon
    fwhm_ev = 2.355 * eres * epsilon
    bins_per_fwhm = fwhm_ev / bin_width_ev
    
    # Kβ validation
    kb_measured = (m2/m1) * (ka_ev/1000)
    kb_err = kb_measured * np.sqrt((err[3]/m2)**2 + (err[0]/m1)**2 - 2*cov[0,3]/(m1*m2))
    res_beta = (kb_measured*1000 - kb_ev)
    res_delta = (kb_measured*1000 - ka_ev) - (kb_ev - ka_ev)
    z_beta = res_beta / (kb_err*1000) if kb_err > 0 else np.nan
    z_delta = res_delta / (kb_err*1000) if kb_err > 0 else np.nan
    
    # Print results
    print(f"\n{'='*60}")
    print(f"Histogram Binning")
    print(f"{'='*60}")
    print(f"Total bins:     {bins}")
    print(f"ROI range:      {roi[0]:.0f} - {roi[-1]:.0f} ADU")
    print(f"Bin width:      {bin_width_adu:.2f} ADU")
    print(f"Bin width:      {bin_width_e:.3f} e⁻")
    print(f"Bin width:      {bin_width_ev:.2f} eV")
    print(f"Peak FWHM:      {fwhm_ev:.1f} eV")
    print(f"Bins/FWHM:      {bins_per_fwhm:.1f}")
    quality = ('Excellent' if bins_per_fwhm > 20 else 
               'Good' if bins_per_fwhm > 10 else 
               'Adequate' if bins_per_fwhm > 5 else 'Too Coarse')
    print(f"Quality:        {quality}")
    print(f"{'='*60}")
    
    print(f"\n{'='*60}")
    print(f"Fit Results")
    print(f"{'='*60}")
    print(f"Gain:       {gain:.3f} ± {g_err:.3f} ADU/e⁻")
    print(f"Resolution: {eres:.3f} ± {e_err:.3f} e⁻")
    print(f"FWHM:       {fwhm_ev:.1f} ± {2.355*e_err*epsilon:.1f} eV")
    print(f"χ²/ndf:     {fit['chi2']/fit['ndf']:.2f} ({fit['chi2']:.0f}/{fit['ndf']})")
    print(f"{'-'*60}")
    print(f"Fano:       {s_fano:.2f} e⁻")
    print(f"Readout:    {s_read:.2f} e⁻ ({n_samp} samp)")
    print(f"Readout1:   {s_read1:.2f} e⁻ (single)")
    print(f"Unexplained:{s_ux:.2f} e⁻ ({s_ux**2/eres**2*100:.1f}%)")
    print(f"{'-'*60}")
    print(f"Kβ/Kα:      {m2/m1:.4f} (theo: {kb_ev/ka_ev:.4f})")
    print(f"Kβ energy:  {kb_measured:.3f}±{kb_err:.3f} keV (theo: {kb_ev/1000:.4f})")
    print(f"ΔE:         {(kb_measured*1000-ka_ev):.1f} eV (theo: {kb_ev-ka_ev:.1f})")
    print(f"Events:     {len(xrays):,}/{len(pipe.candidates):,} ({len(xrays)/len(pipe.candidates)*100:.1f}%)")
    print(f"Residual:   {res_beta:+.1f} ± {kb_err*1000:.1f} eV (z={z_beta:.2f})")
    print(f"ΔE resid:   {res_delta:+.1f} ± {kb_err*1000:.1f} eV (z={z_delta:.2f})")
    print(f"{'='*60}\n")
    
    # Plot
    if show:
        c1, c2, c3 = 'steelblue', 'crimson', 'gray'
        plt.figure(figsize=(10,5))
        plt.hist(xrays['flux'], bins=bins, alpha=0.5, color=c1, label='Data')
        plt.axvspan(ctr[msk].min(), ctr[msk].max(), alpha=0.15, color=c3, label='Fit Region')
        fit_func = fit['fit_func']
        plt.plot(ctr[msk], fit_func(ctr[msk], *opt), lw=0.5, color=c2, label='Fit')
        plt.xlabel('Flux (ADU)')
        plt.ylabel('Counts')
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    # Return structure
    results = {
        'gain': gain, 'gain_err': g_err,
        'eres': eres, 'eres_err': e_err,
        'fwhm_ev': fwhm_ev,
        'chi2_ndf': fit['chi2']/fit['ndf'],
        's_fano': s_fano, 's_read': s_read, 's_read1': s_read1, 's_ux': s_ux,
        'kb_ratio': m2/m1, 'kb_measured': kb_measured, 'kb_err': kb_err,
        'z_beta': z_beta, 'z_delta': z_delta,
        'n_filtered': len(xrays), 'n_total': len(pipe.candidates),
        'opt': opt, 'cov': cov, 'fit': fit,
        'xrays': xrays, 'bins': bins, 'roi': roi,
        'cnt': cnt, 'ctr': ctr, 'msk': msk,
        'epsilon': epsilon, 'ka_ev': ka_ev, 'ref_e': ref_e,
        'm1': m1, 's1': s1, 'a1': a1,
        'm2': m2, 's2': s2, 'a2': a2,
        'tau': tau, 'f_tail': f_tail, 'use_exptail': use_exptail
    }
    return results
