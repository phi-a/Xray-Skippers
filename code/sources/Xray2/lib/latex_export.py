"""
Generate LaTeX algorithm descriptions for documentation.
"""

def kde_mode_algorithm_latex():
    """
    Returns LaTeX code describing the KDE mode fitting algorithm.
    Can be pasted into Iguana LaTeX or Beamer presentations.
    Double-column format for 16:9 slides.
    """
    latex = r"""\documentclass{article}
\usepackage{amsmath}
\usepackage{multicol}
\pagestyle{empty}
\begin{document}

\begin{frame}{KDE Mode Ridge Fitting Algorithm}

\textbf{Objective:} Find flux mode at each y-position to trace charge transfer loss.

\vspace{0.2cm}

\begin{multicols}{2}

\textbf{Statistical Principle:}
\begin{itemize}
    \item Flux $f(E|y)$ has scatter from noise, splits
    \item Mode = robust central tendency
    \item KDE estimates PDF from samples
\end{itemize}

\vspace{0.2cm}

\textbf{Algorithm:}
\begin{enumerate}
    \item \textbf{Binning:} Partition y into $N_{\text{bins}}$ bins
    \begin{equation*}
    y_i \in [y_{\min} + i\Delta y, \ldots]
    \end{equation*}
    
    \item \textbf{KDE Mode:} For $\{E_j\}$ in bin $i$:
    \begin{equation*}
    \text{mode}_i = \arg\max_E \sum_{j} K\left(\frac{E - E_j}{h}\right)
    \end{equation*}
    where $K$ = Gaussian, $h$ = bandwidth
    
    \item \textbf{Ridge:} $\{(y_i, \text{mode}_i)\}$ with $\geq n_{\min}$ events

\columnbreak
    
    \item \textbf{Smooth:} Boxcar filter width $w$
    \begin{equation*}
    \text{mode}_i^{\text{sm}} = \frac{1}{w} \sum_{k} \text{mode}_k
    \end{equation*}
    
    \item \textbf{Outliers:} MAD rejection
    \begin{equation*}
    |r_i - \text{med}(r)| < \sigma \cdot 1.4826 \cdot \text{MAD}(r)
    \end{equation*}
    $r_i$ = residual from prelim fit
    
    \item \textbf{Fit:} Weighted regression $w_i$ = counts
    \begin{equation*}
    E(y) = m \cdot y + b
    \end{equation*}
    \begin{equation*}
    \text{CTI} = -\frac{m}{b}
    \end{equation*}
\end{enumerate}

\end{multicols}

\vspace{0.1cm}

\textbf{Threshold:} Test $\sigma \in \{2.0, 2.5, 3.0, 4.0\}$, pick max ridge points.

\end{frame}

\end{document}
"""
    return latex


def cti_uniform_model_latex():
    """
    Returns LaTeX code for CTI uniform distribution model.
    (Your existing model)
    """
    latex = r"""\documentclass{article}
\usepackage{amsmath}
\pagestyle{empty}
\begin{document}

\begin{frame}{CTI Uniform Distribution Model}

\textbf{From Y-gradient analysis:}
\begin{itemize}
    \item Ridge fit: $E(y) = m \cdot y + b$ \quad [ADU vs pixel]
    \item Fit span: $N_y$ pixels across Fe-55 region
\end{itemize}

\vspace{0.3cm}

\textbf{Energy spread across detector:}
\begin{equation}
\Delta E = \frac{|m| \cdot N_y}{g} \quad \text{[e}^-\text{]}
\end{equation}
where $g$ = gain [ADU/e$^-$]

\vspace{0.3cm}

\textbf{Uniform distribution broadening:}
\begin{equation}
\sigma_{\text{CTI}} = \frac{\Delta E}{\sqrt{12}} = \frac{|m| \cdot N_y}{g \sqrt{12}}
\end{equation}

\vspace{0.3cm}

\textbf{Average charge loss:}
\begin{equation}
\text{Charge loss} = \frac{\Delta E}{2}
\end{equation}

\end{frame}

\end{document}
"""
    return latex


def combined_cti_latex():
    """
    Returns combined LaTeX with both algorithm and model.
    Two-slide format for presentations.
    """
    latex = r"""\documentclass{beamer}
\usepackage{amsmath}
\usetheme{default}

\begin{document}

%% Slide 1: Algorithm
\begin{frame}{KDE Mode Ridge Fitting Algorithm}

\textbf{Objective:} Find the mode of flux distribution at each y-position to trace charge transfer loss.

\vspace{0.2cm}

\textbf{Statistical Principle:}
\begin{itemize}
    \item Flux at position $y$: $f(E|y)$ contains scatter from noise, split events
    \item Mode = most probable value = robust central tendency
    \item KDE estimates continuous PDF from discrete samples
\end{itemize}

\vspace{0.2cm}

\textbf{Algorithm Steps:}
\begin{enumerate}
    \item \textbf{Binning:} Partition y-axis into $N_{\text{bins}}$ bins
    \item \textbf{KDE Mode:} For events $\{E_j\}$ in bin $i$:
    \begin{equation}
    \text{mode}_i = \arg\max_E \left[\sum_{j} K\left(\frac{E - E_j}{h}\right)\right]
    \end{equation}
    \item \textbf{Ridge:} $\{(y_i, \text{mode}_i)\}$ for bins with $\geq n_{\min}$ events
    \item \textbf{Smoothing:} Boxcar filter width $w$
    \item \textbf{Outliers:} MAD-based rejection at threshold $\sigma_{\text{thresh}}$
    \item \textbf{Fit:} Weighted linear regression, select best $\sigma_{\text{thresh}}$
\end{enumerate}

\end{frame}

%% Slide 2: CTI Model
\begin{frame}{CTI Uniform Distribution Model}

\textbf{From Y-gradient ridge fit:}
\begin{itemize}
    \item $E(y) = m \cdot y + b$ \quad [ADU vs pixel]
    \item Fit span: $N_y$ pixels across Fe-55 region
\end{itemize}

\vspace{0.3cm}

\textbf{Energy spread across detector:}
\begin{equation}
\Delta E = \frac{|m| \cdot N_y}{g} \quad \text{[e}^-\text{]}
\end{equation}
where $g$ = gain [ADU/e$^-$]

\vspace{0.3cm}

\textbf{Uniform distribution broadening:}
\begin{equation}
\sigma_{\text{CTI}} = \frac{\Delta E}{\sqrt{12}} = \frac{|m| \cdot N_y}{g \sqrt{12}}
\end{equation}

\vspace{0.3cm}

\textbf{Average charge loss:}
\begin{equation}
\text{Charge loss} = \frac{\Delta E}{2}, \quad \text{CTI} = -\frac{m}{b}
\end{equation}

\end{frame}

\end{document}
"""
    return latex


def print_latex(latex_type='algorithm'):
    """
    Print LaTeX code to console for easy copying.
    
    Parameters
    ----------
    latex_type : str
        'algorithm' - KDE algorithm only
        'model' - CTI model only  
        'combined' - Both slides (Beamer format)
    """
    if latex_type == 'algorithm':
        latex = kde_mode_algorithm_latex()
    elif latex_type == 'model':
        latex = cti_uniform_model_latex()
    elif latex_type == 'combined':
        latex = combined_cti_latex()
    else:
        raise ValueError("latex_type must be 'algorithm', 'model', or 'combined'")
    
    print(latex)
    print("\n" + "="*60)
    print(f"LaTeX code for '{latex_type}' printed above.")
    print("Copy and paste into Iguana LaTeX or your LaTeX editor.")
    print("="*60)


if __name__ == "__main__":
    # Example usage
    print("KDE Mode Fitting Algorithm - LaTeX Export")
    print("="*60)
    print("\nAvailable functions:")
    print("  - print_latex('algorithm')  # KDE algorithm description")
    print("  - print_latex('model')      # CTI uniform model")
    print("  - print_latex('combined')   # Both slides (Beamer)")
    print("\n")
    
    # Default: print algorithm
    print_latex('algorithm')
