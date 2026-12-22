# Mining sparse contacts for 3D shape classification and regression

A reproducible data mining project. Given 4–32 noisy radial observations, predict the shape family and impute the missing radii. Compare fixed and measurement-dependent feature acquisition under a movement penalty. All objects and readings are synthetic. This is not a real haptic sensor dataset.

![Procedural shape families](objects.png)

## Data dictionary

- shapes.csv contains 808 objects, split labels, family codes and 362 clean radial targets (r0 through r361, rounded to eight decimals). Do not train a classifier on all 362 targets. Reveal only the selected noisy coordinates.
- data.npz contains full precision radius, directions (362 by 3), faces, family and standard Gaussian noise. Observation at vertex j is radius[i,j] + sigma * noise[i,j]. Coordinates are normalized to unit mean radius per object.
- 0 = ellipsoid, 1 = rounded box, 2 = three lobes, 3 = unseen local relief. Train IDs 0–599, validation 600–647, test 648–807. Family 3 is evaluated for regression only.
- grid.csv lists validation scores. results.csv and adaptive.csv contain one row per method, test object, noise SD and budget. Travel is summed angular displacement in radians. Chamfer is symmetric unsquared mean nearest-neighbor distance. Coverage uses marginal moment intervals. Path indexes are zero based. p0–p2 are posterior model probabilities.
- classification.csv reports accuracy, macro F1 and nIJ (true class I, predicted J). missing.csv evaluates unobserved vertices only.

## Reproduction

Tested on Python 3.12, CPU. In a clean virtual environment run in sequence:

    python -m pip install -r requirements.txt
    python run.py
    python adaptive.py
    python mining.py
    python summary.py
    python plots.py
    python export.py
    python demo.py

Run scripts sequentially. Importing run.py regenerates the same synthetic arrays with seed 6312 and writes data.npz. The frozen hybrid settings in adaptive.py and mining.py correspond to the best mixed configuration in grid.csv. Classification models are tuned by validation macro F1. The bootstrap uses seed 42. Reproduction overwrites generated data, figures and metrics. Floating-point ties may differ across systems.

## Results

At 16 observations, fixed-route macro F1 is 0.942 for the mixture classifier, 0.909 for an RBF SVM and 0.683 for a random forest. Missing-only RMSE falls from 0.0450 to 0.0416 when the same mixture chooses its own route. At 32 observations, the adaptive model struggles with unseen local relief.

![Budget and subgroup results](curves.png)

Download the repository and open demo.html locally. Drag to rotate, move the slider to replay the Short policy, and export OBJ. The viewer replays stored inference steps and provides no physical force feedback.

## Reading

- [Cohn, Ghahramani and Jordan, Active Learning with Statistical Models](https://arxiv.org/abs/cs/9603104)
- [Rasmussen and Williams, Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/)
- [Smith et al., Active 3D Shape Reconstruction from Vision and Touch](https://arxiv.org/abs/2107.09584)
- [Wang et al., Touch2Shape](https://arxiv.org/abs/2505.13091)
