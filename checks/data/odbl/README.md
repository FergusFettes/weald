# Reserve plots, under the ODbL

Contains information from *Calibration data for empirical mortality models of 18 European tree species* (Hülsmann, L., Bugmann, H., Cailleret, M., Brang, P., Meyer, P.; EnviDat, 2017; https://doi.org/10.16904/envidat.27), which is made available here under the Open Database License (ODbL) v1.0, https://opendatacommons.org/licenses/odbl/1-0/. Individual contents are under the Database Contents License (DbCL) v1.0, https://opendatacommons.org/licenses/dbcl/1-0/. Please also cite Hülsmann et al. 2018, *Ecological Applications* 28:522-540, https://doi.org/10.1002/eap.1668.

- **`hulsmann2018_plots.csv`:** a row a plot, worked out by weald. `tools/hulsmann_plots.py` rebuilds it from the source file and says whether the two agree.
- **`hulsmann2018_parts.csv`:** the reserves' names, dealt by weald into build, test and sealed.

`country` is wrong for one plot: Bois de Chênes 10 is Swiss. The script says why. No check reads the column.

What is made from these tables and shown to others, a figure or a score, must carry the first sentence above (ODbL 4.3).
