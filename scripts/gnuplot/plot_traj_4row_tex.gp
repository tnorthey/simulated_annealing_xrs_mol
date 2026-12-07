# Four-row trajectory figure from a trajectory_diagnostics.py frames CSV:
#   rows 1-3: C1-C6, phi_C1C2C5C6, phi_C2C3C4C5 -- target (black line), single sweep
#             (translucent points), all passes (solid points, +-1 SD bars; torsion means
#             and bars unwrapped onto the target's branch);
#   row 4:    chi2 of the lowest-chi2 quartile (median) for both, on a log axis, with the
#             one-frame change of the target signal chi2_adj (black dashed).
# Required -e variables: DATA (CSV path), OUTBASE (output stem, .tex written),
#   Y1MIN Y1MAX YTIC1, Y2MIN Y2MAX YTIC2, Y3MIN Y3MAX YTIC3 (linear rows) and
#   Y4MIN Y4MAX (log row; decades). scripts/bash/plot_traj_4row.sh computes them.
# Optional: SHADE_LO/SHADE_HI (fs; shaded window), W, H, COL{1,2,3,4}, SINGLE_ALPHA
#   (opacity of the single-sweep points), NAME_SINGLE, NAME_MULTI, NAME_TARGET.

if (!exists("W")) W = 4.0
if (!exists("H")) H = 4.6
if (!exists("COL1")) COL1 = "#1b9e77"
if (!exists("COL2")) COL2 = "#d95f02"
if (!exists("COL3")) COL3 = "#7570b3"
if (!exists("COL4")) COL4 = "#1a4480"
if (!exists("SINGLE_ALPHA")) SINGLE_ALPHA = 0.4
if (!exists("NAME_SINGLE")) NAME_SINGLE = "single sweep"
if (!exists("NAME_MULTI")) NAME_MULTI = "three passes"
if (!exists("NAME_TARGET")) NAME_TARGET = "target"

# gnuplot colours are #AARRGGBB with AA = transparency (00 opaque, ff invisible)
alpha_byte(a) = sprintf("%02x", int(255.0*(1.0 - a) + 0.5))
with_alpha(col, a) = "#".alpha_byte(a).substr(col, 2, 7)
PS = 0.45

eval "set terminal cairolatex pdf standalone size ".sprintf("%g", W).",".sprintf("%g", H).\
     " font 'Latin Modern Roman,10' dashed color header '\\usepackage[version=4]{mhchem}'"
set output sprintf("%s.tex", OUTBASE)

set datafile separator comma
set datafile columnheaders
set datafile missing "nan"

set border linewidth 1.2
set tics scale 0.75
set xtics mirror 50
set ytics mirror
set mxtics 2
set grid back xtics ytics lw 0.6 lc rgb "#D0D0D0"
# gnuplot 6 blanks a disc of radius pointintervalbox x pointsize around error-bar points,
# which shows as a white halo over the shading and hides short bars
set pointintervalbox 0
set xrange [-3:203]
unset key

MLEFT = 0.16
MRIGHT = 0.975
MBOTTOM = 0.095
MTOP = 0.95
REL1 = 0.27; REL2 = 0.27; REL3 = 0.27; REL4 = 0.19
RELSUM = REL1 + REL2 + REL3 + REL4
AV = MTOP - MBOTTOM
Y34 = MBOTTOM + AV*REL4/RELSUM
Y23 = Y34 + AV*REL3/RELSUM
Y12 = Y23 + AV*REL2/RELSUM
set lmargin at screen MLEFT
set rmargin at screen MRIGHT

if (exists("SHADE_LO") && exists("SHADE_HI")) {
    set object 1 rect from SHADE_LO, graph 0 to SHADE_HI, graph 1 behind \
        fc rgb "#E8E8E8" fs solid 1.0 noborder
}

YLAB_X = 0.04
set multiplot
set label 101 '\ce{C1-C6} (\AA)' at screen YLAB_X, screen 0.5*(MTOP+Y12) center rotate by 90
set label 102 '$\phi_{\ce{C1C2C5C6}}$ ($^\circ$)' at screen YLAB_X, screen 0.5*(Y12+Y23) center rotate by 90
set label 103 '$\phi_{\ce{C2C3C4C5}}$ ($^\circ$)' at screen YLAB_X, screen 0.5*(Y23+Y34) center rotate by 90
set label 104 '$\chi^2$' at screen YLAB_X, screen 0.5*(Y34+MBOTTOM) center rotate by 90

# ---- row 1: C1-C6 (carries the key, above the panel) ----
set key at screen 0.5*(MLEFT+MRIGHT), screen 0.995 center top horizontal maxrows 1 \
    reverse Left samplen 1.5 width 2 noopaque nobox
set tmargin at screen MTOP
set bmargin at screen Y12
set format x ""
set yrange [Y1MIN:Y1MAX]
set ytics YTIC1
set mytics 2
plot keyentry with lines lw 1.5 lc rgb "#000000" title NAME_TARGET, \
     keyentry with points pt 7 ps 0.6 lc rgb with_alpha("#404040", SINGLE_ALPHA) title NAME_SINGLE, \
     keyentry with points pt 7 ps 0.6 lc rgb "#404040" title NAME_MULTI, \
     DATA using "time_fs":"single_r16_mean" with points pt 7 ps PS lc rgb with_alpha(COL1, SINGLE_ALPHA) notitle, \
     DATA using "time_fs":"multi_r16_mean":"multi_r16_sd" with yerrorbars ps 0 lw 0.8 lc rgb COL1 notitle, \
     DATA using "time_fs":"multi_r16_mean" with points pt 7 ps PS lc rgb COL1 notitle, \
     DATA using "time_fs":"target_r16" with lines lw 1.5 lc rgb "#000000" notitle
unset key
unset label

# ---- row 2: phi C1C2C5C6 ----
set tmargin at screen Y12
set bmargin at screen Y23
set yrange [Y2MIN:Y2MAX]
set ytics YTIC2
plot DATA using "time_fs":"single_phi1256_mean_unwrapped" with points pt 7 ps PS lc rgb with_alpha(COL2, SINGLE_ALPHA) notitle, \
     DATA using "time_fs":"multi_phi1256_mean_unwrapped":"multi_phi1256_sd" with yerrorbars ps 0 lw 0.8 lc rgb COL2 notitle, \
     DATA using "time_fs":"multi_phi1256_mean_unwrapped" with points pt 7 ps PS lc rgb COL2 notitle, \
     DATA using "time_fs":"target_phi1256_unwrapped" with lines lw 1.5 lc rgb "#000000" notitle

# ---- row 3: phi C2C3C4C5 ----
set tmargin at screen Y23
set bmargin at screen Y34
set yrange [Y3MIN:Y3MAX]
set ytics YTIC3
plot DATA using "time_fs":"single_phi2345_mean_unwrapped" with points pt 7 ps PS lc rgb with_alpha(COL3, SINGLE_ALPHA) notitle, \
     DATA using "time_fs":"multi_phi2345_mean_unwrapped":"multi_phi2345_sd" with yerrorbars ps 0 lw 0.8 lc rgb COL3 notitle, \
     DATA using "time_fs":"multi_phi2345_mean_unwrapped" with points pt 7 ps PS lc rgb COL3 notitle, \
     DATA using "time_fs":"target_phi2345_unwrapped" with lines lw 1.5 lc rgb "#000000" notitle

# ---- row 4: chi2 ----
set tmargin at screen Y34
set bmargin at screen MBOTTOM
set format x "%g"
set xlabel '$t$ (fs)' offset 0,0.3
set logscale y
set format y '$10^{%T}$'
set yrange [Y4MIN:Y4MAX]
set ytics 10
set mytics 10
set key at graph 0.02, graph 0.97 left top horizontal maxrows 1 reverse Left \
    samplen 1.5 width 1 noopaque nobox
plot DATA using "time_fs":"single_chi2_median" with points pt 7 ps PS lc rgb with_alpha(COL4, SINGLE_ALPHA) notitle, \
     DATA using "time_fs":"multi_chi2_median" with points pt 7 ps PS lc rgb COL4 title '$\chi^2_{\mathrm{SA}}$', \
     DATA using "time_fs":"chi2_adj" with lines dt 2 lw 1.5 lc rgb "#000000" title '$\chi^2_{\mathrm{adj}}$'

unset multiplot
unset output
