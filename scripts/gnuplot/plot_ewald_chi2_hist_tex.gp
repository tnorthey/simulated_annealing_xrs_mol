#!/usr/bin/env gnuplot
# ------------------------------------------------------------------------------
# Histogram of chi^2 for the oriented Ewald-sphere fits, bars below CHI2_CUT in blue and
# the rest in red, as the published PLOT_HISTOGRAM_DSIGNAL_QMAX8 panel (which the paper
# rotates by 90 degrees beside the scatter plot).
#
# Input: DATA (chi^2 in column 1). Bins of width BIN between HMIN and HMAX; chi^2 above
# HMAX is not drawn. Output: standalone LaTeX <OUTBASE>.tex (epslatex).
#   gnuplot -e "DATA='results/chi2_rmsd.dat';OUTBASE='hist';CHI2_CUT=0.5;HMIN=0.3;HMAX=1;BIN=0.025" \
#       scripts/gnuplot/plot_ewald_chi2_hist_tex.gp
# ------------------------------------------------------------------------------
if (!exists("DATA")) DATA = "chi2_rmsd.dat"
if (!exists("OUTBASE")) OUTBASE = "figure_ewald_chi2_hist"
if (!exists("CHI2_CUT")) CHI2_CUT = 0.5
if (!exists("HMIN")) HMIN = 0.3
if (!exists("HMAX")) HMAX = 1.0
if (!exists("BIN")) BIN = 0.025
if (!exists("XTIC")) XTIC = 0.2
if (!exists("YTIC")) YTIC = 10
CHI2_CUT = CHI2_CUT + 0.0
HMIN = HMIN + 0.0
HMAX = HMAX + 0.0
BIN = BIN + 0.0

reset
set terminal epslatex standalone color colortext 10 font "Helvetica,12" size 3.0, 1.05
set output OUTBASE . ".tex"

bin(x) = HMIN + BIN * (floor((x - HMIN) / BIN) + 0.5)
inside(x) = (x >= HMIN && x < HMAX)
set boxwidth BIN * 0.95 absolute
set style fill solid 0.6 noborder
set xrange [HMIN : HMAX]
set yrange [0 : *]
set xtics XTIC
set ytics YTIC
set mytics 2
set tics front
unset key
set lmargin 4
set rmargin 1
set tmargin 0.5
set bmargin 2.2
set format x "%g"
plot DATA u (inside($1) && $1 < CHI2_CUT ? bin($1) : 1/0):(1) smooth frequency w boxes lc rgb '#0072bd', \
     DATA u (inside($1) && $1 >= CHI2_CUT ? bin($1) : 1/0):(1) smooth frequency w boxes lc rgb '#a2142f'
print sprintf("Wrote %s.tex", OUTBASE)
