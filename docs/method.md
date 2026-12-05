# Mathematical formulation

A canvas is an ordered sequence of elliptical Gaussian brush strokes. Each stroke has center, two radii, orientation, RGB color and opacity. At pixel p its alpha is opacity times exp(-2 q(p)), where q is the squared elliptical distance after rotation. The new canvas is (1-alpha) times the previous canvas plus alpha times RGB.

The objective is mean squared RGB reconstruction error on values in [0,1]. For fixed alpha, the optimal unconstrained color is the sum of alpha times (target - (1-alpha) canvas), divided by the sum of alpha squared, independently in each channel. Clipping to [0,1] solves the box-constrained least-squares problem.

The uniform baseline samples centers uniformly. Adaptive sampling uses squared RGB residual energy as its categorical distribution, with a small positive floor. Both methods use the same candidate count, seed, and radius schedule. The current schedule is 0.62 + 0.20 min(H,W) (1-t)^4 pixels, with fine radii down to 0.40 pixels. Candidate geometry is scored in a three-radius window for efficiency; the selected stroke is rendered on the full canvas and accepted only if its exact MSE decreases. Only strict improvements are accepted, so the recorded loss is non-increasing. The budget counts search iterations; fewer strokes can be accepted.

Differentiable refinement fixes geometry and optimizes the colors and opacities using Adam and sigmoid parameterization. Ordered compositing is evaluated via reverse cumulative products of transmittance. Best-checkpoint selection includes the original stochastic canvas.

This is per-image inverse graphics, not training a generalizable neural network. It does not claim perceptual equivalence or artistic quality from pixel MSE alone. The fixed geometry limits the expressiveness of refinement. The vectorized gradient renderer has memory complexity O(NHW), and the CLI caps the product to limit memory use.

## Evaluation protocol

Use identical targets, budgets and seeds. Report MSE, PSNR, accepted stroke counts, wall time and complete convergence traces. Refinement runtime is incremental and its total cost includes the adaptive search. Repeat with multiple seeds before drawing statistical conclusions. The four bundled original procedural artworks avoid dataset and licensing dependencies. The reference gallery uses a separate JavaScript implementation (same objective and radius schedule, different RNG and local tail truncation), and reports its own measurements rather than claiming PyTorch results.