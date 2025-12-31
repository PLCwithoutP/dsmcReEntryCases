#!/bin/bash
/usr/bin/python3 plot_dimensionless.py singleGraph/0.021/line_rhoN_N2_rhoN_O2.xy --save dimensionless.png
open dimensionless.png

/usr/bin/python3 plot.py singleGraph/0.014/line_rhoN_N2_rhoN_O2.xy --save rhoN.png
open rhoN.png
