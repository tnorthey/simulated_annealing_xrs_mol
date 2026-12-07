#!/usr/bin/env gnuplot
# ------------------------------------------------------------------------------
# Noise floor: chi^2 of every fitted chain against the noise width sigma (log y), for
# qmax = 4 and 8 A^-1 (x offset by -/+DX so the two columns do not overlap), with
# chi^2 of the true structure against the same noisy target as a line per qmax.
#
# Input: ALL  (qmax sigma chi2 ...; noise_floor_text_numbers.py noise_chi2_all.dat)
#        TRUE (qmax sigma chi2_true;  noise_chi2_true.dat)
# Output: standalone LaTeX <OUTBASE>.tex (epslatex); compile with pdflatex.
# ------------------------------------------------------------------------------
if (!exists("ALL")) ALL = "noise_chi2_all.dat"
if (!exists("TRUE")) TRUE = "noise_chi2_true.dat"
if (!exists("OUTBASE")) OUTBASE = "figure_noise_floor_chi2"
if (!exists("DX")) DX = 0.015

reset
set terminal epslatex standalone color colortext 10 font "Helvetica,12" \
    header "\\usepackage{amsmath}\\usepackage{bm}" size 4.0, 2.8
set output OUTBASE . ".tex"

set style line 102 lc rgb '#808080' lt 0 lw 3
set grid back ls 102
set logscale y 10
set format y "$10^{%L}$"
set mytics 10
set xrange [-0.06:1.06]
set xtics 0.2
set format x "%g"
set xlabel "$\\sigma$" offset 0,0.4
set ylabel "$\\chi^2$" offset 1.5,0
if (exists("YMIN") && exists("YMAX")) set yrange [YMIN+0.0 : YMAX+0.0]
set key bottom right opaque box spacing 1.3 width -6 samplen 2

C4 = '#000000'
C8 = '#d62728'
plot ALL  u ($1 == 4 ? $2 - DX : 1/0):3 w p pt 1 ps 0.8 lw 2 lc rgb C4 \
          t '$q_\mathrm{max} = 4$~\AA$^{-1}$', \
     ALL  u ($1 == 8 ? $2 + DX : 1/0):3 w p pt 1 ps 0.8 lw 2 lc rgb C8 \
          t '$q_\mathrm{max} = 8$~\AA$^{-1}$', \
     TRUE u ($1 == 4 && $2 > 0 ? $2 : 1/0):3 w l dt 2 lw 3 lc rgb C4 \
          t '$\bm{R}_\mathrm{target}$, $q_\mathrm{max} = 4$', \
     TRUE u ($1 == 8 && $2 > 0 ? $2 : 1/0):3 w l dt 2 lw 3 lc rgb C8 \
          t '$\bm{R}_\mathrm{target}$, $q_\mathrm{max} = 8$'
print sprintf("Wrote %s.tex", OUTBASE)
