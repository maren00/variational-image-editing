# Variational Image Editing

Colorization, in-painting, seamless cloning and segmentation, each written as the minimization of an energy and implemented with NumPy and SciPy.

![A grayscale photo with color scribbles, the colorized result and the original photo](assets/hero.png)

## Overview

Many image editing tasks have no unique answer: a gray pixel could have had many colors, and a hole could have contained anything. Variational methods choose an answer by defining an energy that is low for plausible images and minimizing it subject to what is known (a few color strokes, the pixels around a hole, the border of a pasted region).

The practical difficulty is in the optimization. There is one unknown per pixel, so the linear systems have 10⁴ to 10⁶ unknowns and can be badly conditioned, some useful penalties are not differentiable, and some energies are not convex. This repository follows four methods from the energy to a working solver:

| Method | Energy | Optimality condition | Solvers |
|---|---|---|---|
| [Colorization](#colorization) | intensity-weighted differences of chroma | sparse linear system, or saddle point for TV | direct, Jacobi, Gauss-Seidel, CG, GMRES, BiCGSTAB, ILU, AMG; Chambolle-Pock |
| [In-painting](#in-painting) | $\lVert \nabla u \rVert^2$ or $\lVert \Delta u \rVert^2$ | Laplace or biharmonic equation | direct, gradient descent, Jacobi, steepest descent, CG |
| [Poisson editing](#poisson-editing) | $\lVert \nabla u - v \rVert^2$ | Poisson equation | direct, matrix-free CG |
| [Chan-Vese segmentation](#chan-vese-segmentation) | two region means plus boundary length | curvature flow, or saddle point after relaxation | semi-implicit level sets; Chambolle-Pock |

Built in a team of four.

## Approach

```mermaid
flowchart LR
    A[Known data<br/>scribbles, pixels, gradients] --> B[Energy E]
    B --> C{Structure}
    C -->|quadratic| D[Sparse linear system<br/>known pixels eliminated]
    C -->|convex, not smooth| E[Saddle point<br/>Chambolle-Pock]
    C -->|not convex| F[Level set flow<br/>or convex relaxation]
    D --> G[Edited image]
    E --> G
    F --> G
```

In-painting and Poisson editing share one problem, $\min_u \tfrac12 u^\top Q u - c^\top u$ subject to $u_K = f_K$ on the known pixels $K$. Eliminating those pixels leaves a symmetric positive definite system for the unknown ones:

```math
Q_{UU}\, u_U = c_U - Q_{UK}\, f_K .
```

Colorization uses the same elimination with an image-dependent matrix.

### Colorization

This part reimplements *Colorization using Optimization* (Levin, Lischinski and Weiss, 2004) and extends it. The intensity $Y$ is known everywhere and the two chroma channels only on the scribbles. Each pixel should have the weighted average color of its neighbors:

```math
J(U) = \sum_r \Big( U(r) - \sum_{s \in N(r)} w_{rs}\, U(s) \Big)^2, \qquad w_{rs} \propto \exp\!\left( -\frac{(Y(r) - Y(s))^2}{2 \sigma_r^2} \right),
```

so color flows between pixels of similar intensity and stops at edges. Three related systems are implemented, because the paper's text, the authors' published code and the graph Laplacian used in segmentation are not the same problem:

| `system` | Equation for the free pixels | Property |
|---|---|---|
| `average` | $(I - W) U = 0$ | what the authors' code solves; not symmetric |
| `least_squares` | $(I - W)^\top (I - W) U = 0$ | minimizes $J$; symmetric, but squaring the operator worsens the conditioning |
| `laplacian` | $(D - S) U = 0$, with $S = \tfrac12 (W + W^\top)$ | symmetric, so CG and multigrid apply |

**Huber-TV extension.** With a squared penalty, a color step costs less when it is spread over many pixels than when it is sharp, so color bleeds across faint intensity edges. The extension keeps the weights and changes the penalty:

```math
\min_u \sum_{(r,s)} g_{rs}\, \varphi_h(u_r - u_s) \quad \text{s.t. } u = \text{scribbles on } S, \qquad \varphi_h(t) = \begin{cases} t^2 / 2h & |t| \le h \\ |t| - h/2 & |t| > h \end{cases}
```

Large differences cost the same however they are spread, so the step moves to the cheapest place, the intensity edge. Small differences stay quadratic, which preserves gradual shading. The problem is solved in saddle-point form with the Chambolle-Pock algorithm and diagonal preconditioning, starting from the quadratic solution.

![Left: chroma along one row for the quadratic, TV and Huber-TV models. Right: two colors with the same luminance mix](assets/colorization_tv.png)

### In-painting

The harmonic model fills a hole like a stretched membrane ($\Delta u = 0$) and the biharmonic model like a thin plate ($\Delta^2 u = 0$), which also continues slopes into the hole. A third option learns a linear predictor from the pixels around the hole and minimizes its prediction error, which suits textures. Gradient descent, Jacobi, steepest descent and conjugate gradient are written by hand to study convergence.

### Poisson editing

Pasting gradients instead of pixels hides the seam. The result solves $\Delta u = \operatorname{div} v$ inside the region with $u = f$ on its border, and the choice of guidance field $v$ gives different edits: cloning, mixed gradients, texture flattening, relighting, monochrome transfer and seamless tiling. The border condition is either exact (direct solver) or a penalty (matrix-free CG). For compositing, a least-squares similarity transform (orthogonal Procrustes) first aligns the source with the destination.

### Chan-Vese segmentation

The image is approximated by two constants separated by a short curve:

```math
E(c_1, c_2, C) = \mu\, \mathrm{Length}(C) + \lambda_1 \int_{\text{in}} (f - c_1)^2 + \lambda_2 \int_{\text{out}} (f - c_2)^2 .
```

The curve is the zero level set of a function that evolves with a semi-implicit scheme. The data term is replaceable: region means, color vectors, or Gaussians with their own variance. Because this energy has local minima, the repository also solves the convex relaxation over $u \in [0, 1]$, where the duality gap certifies the result.

## Results

All numbers below are written to `results/*.json` by the scripts in `demos/`, except the comparison with the authors' code, which needs their files.

### Colorization

**Agreement with the published code.** On four inputs processed with the authors' MATLAB code, the `average` system differs by at most 1 gray level out of 255 at any pixel (PSNR between the two outputs: 56.0 to 57.8 dB). `demos/compare_reference.py` repeats this check on files you supply; the authors' code and images are not redistributed here.

**Color photos.** Three photos are converted to gray and colorized from simulated strokes that cover 6 to 7% of the pixels. Each stroke takes the median true color under it. PSNR against the original, in dB:

| Photo | Gray input | Quadratic | Pure TV | Huber-TV |
|---|---|---|---|---|
| `coffee` | 14.24 | 26.88 | **27.19** | 26.50 |
| `chelsea` | 19.43 | 32.48 | 30.95 | **32.82** |
| `rocket` | 22.23 | 26.93 | 26.52 | **27.30** |

![Scribbles, quadratic result, Huber-TV result and original for two photos](assets/colorization_photos.png)

Huber-TV gains 0.3 to 0.4 dB on two photos and loses 0.4 dB on the third, so it is not a uniform improvement. Its benefit is clearest at faint edges, as in the one-row example above. It also takes up to 3,000 primal-dual iterations per channel, against one sparse factorization. With one stroke layout per photo, these differences are indicative only.

**Limitations.** Colors that no stroke provides cannot appear: the orange lamps in `rocket` stay white, and the spoon in `coffee` turns red. Two regions with equal luminance have no edge between them, so their colors mix.

**Solvers.** On the `laplacian` system of a 128 × 128 synthetic image, multigrid-preconditioned CG needs 24 iterations to reach a relative residual of 10⁻⁶ and plain CG needs 324. Jacobi, which is literally color diffusion, and Gauss-Seidel have not converged after 2,000.

![Intermediate colorizations of three solvers and their residual curves](assets/colorization_solvers.png)

### In-painting

![Damaged photo and texture filled by the three methods](assets/inpainting.png)

PSNR inside the hole, in dB (one damage mask per image):

| Image | Missing | Harmonic | Biharmonic | Linear prediction |
|---|---|---|---|---|
| Photo | 7.9% | 24.15 | **26.23** | 18.00 |
| Periodic texture | 18.2% | 14.92 | 14.49 | exact up to round-off |

The learned predictor recovers a texture made of two sinusoids, which it can represent exactly, and is unstable on the photo.

![Solver convergence and iteration count against hole size](assets/inpainting_solvers.png)

On the photo (5,185 unknowns, relative residual 10⁻⁸), Jacobi needs 1,046 iterations, steepest descent 1,064 and conjugate gradient 94. As a square hole grows, the fitted growth exponents are 1.78 for Jacobi and 0.96 for CG, near the 2 and 1 predicted by the condition number.

### Poisson editing

![Portrait blending and a painting cloned onto bricks](assets/poisson.png)

The seam jump is the mean difference between neighbors on opposite sides of the mask border. It falls from 0.155 for the aligned paste to 0.042 after Poisson blending, close to the 0.047 of the untouched destination. Mixed gradients keep the mortar lines visible through the painting. Fine detail is not harmonized: the blended face stays smoother than the cracked paint around it, and a curl of hair from the source remains at the right.

![Highlight reduction and seamless tiling](assets/poisson_edits.png)

Seamless tiling lowers the mean jump across tile borders from 0.113 to 0.019 (0.013 between other neighbors).

### Chan-Vese segmentation

![Noisy phantoms segmented by thresholding and Chan-Vese](assets/chan_vese.png)

On synthetic images with known regions, one noise realization each:

| Regions differ in | Baseline | Accuracy | Chan-Vese variant | Accuracy |
|---|---|---|---|---|
| mean (0.6 / 0.4, noise 0.25) | Otsu threshold | 65.2% | region means | **99.7%** |
| variance (0.03 / 0.10, equal means) | region means | 50.7% | Gaussian data term | **99.2%** |

![Coins, a local minimum of the level set method and the convex relaxation](assets/chan_vese_convex.png)

- On the coins image, the bright background at the top is merged with some coins (21 components for 24 coins). Subtracting a blurred copy to remove the illumination gives 24.
- Started from a circle around one cluster, the level set stops in a local minimum (energy 376.0). The convex relaxation finds all 11 disks (246.2) with a final duality gap of 4.3 × 10⁻⁴.
- With a time step of 50 the explicit scheme breaks down (60.0% accuracy), while the semi-implicit one reaches 98.9%. At a step of 0.5 the semi-implicit scheme is still evolving after 800 iterations (85.2%).

## Repository structure

```
varedit/
  core/           discrete operators, constrained quadratic solver, metrics
  colorization/   affinities, systems, solvers, Huber-TV, recoloring, command line
  inpainting/     1-D and 2-D in-painting, iterative solvers
  poisson/        Poisson solvers, guidance fields, alignment, editing operations
  chan_vese/      level sets, data terms, convex relaxation, 1-D exact solver
demos/            one script per method; writes assets/ and results/
notebooks/        01_variational_tour.ipynb, a short walk through the four methods
tools/            scribble.py, interactive colorization window (Tk)
tests/            68 tests, including checks against dense KKT solves and brute force
data/             three public-domain reproductions of paintings
results/          numbers measured by the demos
```

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

Regenerate the figures and numbers (the TV runs make the first script much slower than the others):

```bash
python demos/colorization.py
python demos/inpainting.py
python demos/poisson.py
python demos/chan_vese.py
```

Colorize your own photo interactively, or from a gray image and the same image with strokes painted on it (use PNG, because JPEG smears the strokes):

```bash
python tools/scribble.py photo.jpg
python -m varedit.colorization gray.png marked.png -o result.png
python -m varedit.colorization gray.png marked.png -o result.png --model tv --huber 0.02
```

From Python:

```python
from varedit.colorization import colorize
from varedit.inpainting import inpaint_biharmonic
from varedit.poisson import clone, mixed_gradients
from varedit.chan_vese import chan_vese

color = colorize(gray, marked)                      # arrays in [0, 1]
filled = inpaint_biharmonic(image, known)           # known: True where the pixel is valid
blended = clone(source, target, mask, mixed_gradients)
phi, iterations, _ = chan_vese(image, mu=0.2)       # segmentation: phi >= 0
```

No dataset is needed. The demos use synthetic images, photos bundled with scikit-image (`chelsea`, `coffee`, `brick`, `rocket`, `coins`) and the paintings in `data/`.

## Tech stack

Python, NumPy, SciPy (sparse), PyAMG, scikit-image, Pillow, Matplotlib, Tkinter, pytest.

## Acknowledgements

Parts of the in-painting, Poisson and Chan-Vese code (test signals and images, plotting, the curvature discretization, the fixed-step gradient descent) build on supplied starter code. The paintings are Leonardo da Vinci's *Mona Lisa* and *Ginevra de' Benci* (public domain).

## References

- A. Levin, D. Lischinski, Y. Weiss. Colorization using Optimization. *ACM Transactions on Graphics (SIGGRAPH)*, 2004. [doi:10.1145/1015706.1015780](https://doi.org/10.1145/1015706.1015780)
- A. Chambolle, T. Pock. A first-order primal-dual algorithm for convex problems with applications to imaging. *JMIV*, 2011.
- T. Pock, A. Chambolle. Diagonal preconditioning for first order primal-dual algorithms in convex optimization. *ICCV*, 2011.
- P. Pérez, M. Gangnet, A. Blake. Poisson image editing. *ACM Transactions on Graphics (SIGGRAPH)*, 2003.
- T. Chan, L. Vese. Active contours without edges. *IEEE Transactions on Image Processing*, 2001.
- P. Getreuer. Chan-Vese segmentation. *Image Processing On Line*, 2012.
- T. Chan, S. Esedoglu, M. Nikolova. Algorithms for finding global minimizers of image segmentation and denoising models. *SIAM Journal on Applied Mathematics*, 2006.
