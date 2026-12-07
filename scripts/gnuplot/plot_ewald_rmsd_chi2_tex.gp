#!/usr/bin/env gnuplot
# ------------------------------------------------------------------------------
# Oriented Ewald-sphere fits: chi^2 (log y) against carbon Kabsch RMSD (x), every
# structure as an open circle and those with chi^2 < CHI2_CUT as filled dots, in the
# style of the published PLOT_FIG1_EWALD3D_QMAX8_RMSD_DSIGNAL figure.
#
# Input: DATA, two columns chi^2 RMSD (scripts/bash/extract_chi2_rmsd.sh output).
# Output: standalone LaTeX <OUTBASE>.tex (epslatex); compile with pdflatex.
#   gnuplot -e "DATA='results/chi2_rmsd.dat';OUTBASE='fig';CHI2_CUT=0.5" \
#       scripts/gnuplot/plot_ewald_rmsd_chi2_tex.gp
# Optional: XMIN XMAX YMIN YMAX XTIC.
# ------------------------------------------------------------------------------
if (!exists("DATA")) DATA = "chi2_rmsd.dat"
if (!exists("OUTBASE")) OUTBASE = "figure_ewald_rmsd_chi2"
if (!exists("CHI2_CUT")) CHI2_CUT = 0.5
if (!exists("XTIC")) XTIC = 0.2
CHI2_CUT = CHI2_CUT + 0.0

reset
set terminal epslatex standalone color colortext 10 font "Helvetica,12" \
    header "\\usepackage{amsmath}\\usepackage{bm}" size 4.0, 2.8
set output OUTBASE . ".tex"

set style line 102 lc rgb '#808080' lt 0 lw 3
set grid back ls 102
set logscale y 10
set format y "$10^{%L}$"
set mytics 10
set xtics XTIC
set mxtics 2
set xlabel "RMSD (\\AA)" offset 0,0.4
# YLABEL_DX: the paper trims the left edge, so the label sits further in than usual.
if (!exists("YLABEL_DX")) YLABEL_DX = 3.0
set ylabel "$\\chi^2$" offset YLABEL_DX,0
if (exists("XMIN") && exists("XMAX")) set xrange [XMIN+0.0 : XMAX+0.0]
if (exists("YMIN") && exists("YMAX")) set yrange [YMIN+0.0 : YMAX+0.0]
if (!exists("KEYPOS")) KEYPOS = "top left"
# epslatex sizes the key from the raw LaTeX string, so it comes out too wide; KEYWIDTH narrows it.
if (!exists("KEYWIDTH")) KEYWIDTH = -2
eval "set key " . KEYPOS . " opaque box spacing 1.6 width " . sprintf("%d", KEYWIDTH)

# CUTKEY: legend entry of the filled points (default "R_j^(chi^2 < CHI2_CUT) in S").
if (!exists("CUTKEY")) CUTKEY = '$\bm{R}_j^{(\chi^2 < ' . sprintf("%g", CHI2_CUT) . ')} \in \mathcal{S}$'
plot DATA u 2:1 w p pt 6 ps 1.1 lw 3 lc rgb '#a2142f' t '$\bm{R}_j \in \mathcal{S}$', \
     DATA u 2:($1 < CHI2_CUT ? $1 : 1/0) w p pt 7 ps 0.7 lc rgb '#0072bd' \
         t CUTKEY
print sprintf("Wrote %s.tex", OUTBASE)
