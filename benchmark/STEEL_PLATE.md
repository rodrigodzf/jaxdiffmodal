# Steel plate for the nonlinear learning experiment

Use `PlateParameters.steel()` with `stiffness_term(plate, lam)` and `damping_term(plate, lam)`, where lam contains the positive Laplacian eigenvalues. The original constructor and previous synthetic benchmarks retain their historical defaults.

The simply supported 200 × 300 × 0.5 mm plate has zero applied tension. This isolates geometric nonlinearity from initial membrane stress. The nominal steel values are 210 GPa, 7850 kg/m³ and Poisson’s ratio 0.30, taken from the [European Commission JRC material properties](https://eurocodes.jrc.ec.europa.eu/sites/default/files/2022-06/04a_Eurocodes_Steel_Workshop_SIMOESdaSILVAbyVELJKOVIC.pdf#page=26).

The velocity coefficient is 0.004 times each undamped angular frequency, giving a modal damping ratio of 0.002. This is a modelling choice informed by [measured metal plate loss factors](https://acoustique.ec-lyon.fr/publi/totaro_acta08.pdf#page=10) of 0.003 to 0.005. The measurements used other plates and supports. The constant loss approximation across the spectrum has no calibration to a particular specimen.

The plate mass is 235.5 g and bending rigidity is 2.404 N m. The fundamental is 44.39 Hz with an estimated linear 60 dB decay time of 12.38 s. At 16 kHz, 289 linear modes fall below Nyquist.

## Local check

The [benchmark](steel_plate.py) uses 20 mm Gaussian releases projected onto ten modes and rescaled to the indicated peak on a 101 by 151 grid. Initial velocity is zero. The table gives the largest relative L2 difference (%) over three positions and both displacement and velocity for the first 50 ms. The comparison model uses 128 transverse and 256 Airy modes. All runs use 24 Airy basis functions per axis and whole-trajectory Richardson 2/4. Missing transverse modes are padded with zeros.

| Transverse | Airy | 0.25 mm | 0.5 mm | 1 mm |
|---:|---:|---:|---:|---:|
| 48 | 128 | 0.095 | 0.375 | 5.242 |
| 48 | 192 | 0.095 | 0.376 | 5.298 |
| 64 | 256 | 0.032 | 0.122 | 1.733 |

For the first pilot use 48 transverse and 128 Airy modes up to 0.5 mm. At 48/192 and 0.5 mm the 50 ms difference between Richardson 2/4 and 4/8 is 0.0000032% or less. These comparisons cover only the tested windows and band-limited releases. The 128-mode comparison omits higher modes and is not a full-band reference.

Run `source .venv/bin/activate` and `python -m benchmark.steel_plate` from the repository root. [CSV](steel_plate.csv) differences are fractions.

[Four-second validation and learning pilot](STEEL_PILOT.md)
