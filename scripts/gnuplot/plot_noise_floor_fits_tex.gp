#!/usr/bin/env gnuplot
# ------------------------------------------------------------------------------
# Noise floor: two stacked panels, the noisy target I(q) (crosses) and the lowest-chi^2
# fit (line) at sigma = 0 (top) and sigma = SIG1 (bottom), for q >= QMIN_SHOW.
#
# Input: FIT0, FIT1 (noise_floor_text_numbers.py noise_fit_qmax*_sigma*.dat:
#        q I_target_noisy I_best_fit I_target_noisefree)
# Output: standalone LaTeX <OUTBASE>.tex (epslatex); compile with pdflatex.
# ------------------------------------------------------------------------------
if (!exists("FIT0")) FIT0 = "noise_fit_qmax8_sigma0.dat"
if (!exists("FIT1")) FIT1 = "noise_fit_qmax8_sigma1.0.dat"
if (!exists("SIG1")) SIG1 = "1"
if (!exists("OUTBASE")) OUTBASE = "figure_noise_floor_fits"
if (!exists("QMIN_SHOW")) QMIN_SHOW = 1.5
if (!exists("QMAX_SHOW")) QMAX_SHOW = 8.0
if (!exists("YMIN")) YMIN = 42
if (!exists("YMAX")) YMAX = 112

reset
set terminal epslatex standalone color colortext 10 font "Helvetica,12" \
    header "\\usepackage{amsmath}\\usepackage{bm}" size 4.0, 2.8
set output OUTBASE . ".tex"

set style line 102 lc rgb '#808080' lt 0 lw 3
set grid back ls 102
set xrange [QMIN_SHOW : QMAX_SHOW]
set yrange [YMIN : YMAX]
set ytics 40, 20, 100
set multiplot
set lmargin at screen 0.16
set rmargin at screen 0.97

# top: sigma = 0
set tmargin at screen 0.97
set bmargin at screen 0.575
set format x ""
unset xlabel
set ylabel "$I(q)$" offset 1.5,-3.5
set key top right Left reverse samplen 2 spacing 1.2 width -1
set label 1 '$\sigma = 0$' at graph 0.72, graph 0.42 center front boxed
set style textbox opaque border lw 1
plot FIT0 u 1:2 w p pt 2 ps 0.7 lw 2 lc rgb '#0072bd' t '$I_\mathrm{target}(q)$', \
     FIT0 u 1:3 w l lw 3 lc rgb '#000000' t '$I_\mathrm{predicted}(q)$'

# bottom: sigma = SIG1
set tmargin at screen 0.575
set bmargin at screen 0.18
set format x "%g"
set xlabel "$q$ (\\AA$^{-1}$)" offset 0,0.4
unset ylabel
unset key
set label 1 '$\sigma = ' . SIG1 . '$' at graph 0.72, graph 0.42 center front boxed
plot FIT1 u 1:2 w p pt 2 ps 0.7 lw 2 lc rgb '#0072bd' notitle, \
     FIT1 u 1:3 w l lw 3 lc rgb '#000000' notitle
unset multiplot
print sprintf("Wrote %s.tex", OUTBASE)
