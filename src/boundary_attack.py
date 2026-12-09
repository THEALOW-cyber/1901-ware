"""Label-only (decision-based) TARGETED Boundary Attack.

Reference
---------
Brendel, Rauber & Bethge (2018), "Decision-Based Adversarial Attacks:
Reliable Attacks Against Black-Box Machine Learning Models", ICLR 2018.

Why this works with labels only
-------------------------------
The attack never needs logits, probabilities or gradients.  It only needs an
oracle that answers "is this image labelled as the TARGET class?".  That answer
is available from hard labels alone, which is exactly the label-only threat
model required by the project.

Targeted goal (matches the project threat model)
------------------------------------------------
The desired output class is fixed before the attack starts: for a violating
(dog) image the target is normal (cat).  This is *targeted* evasion / dodging,
not an untargeted "flip any class" attack.  An adversarial point is one whose
label equals ``target_label``.

Algorithm
---------
1. Initialization: find a point far from the original that the model labels
   as ``target_label``.  Besides noise, a real image of the target class is
   used as a fallback (standard, and valid label-only, since the attacker may
   query any image).
2. Boundary walk, repeated until the query budget runs out:
   a. Move the current adversarial point a small step TOWARDS the original.
      If the label is still the target, accept the move (perturbation shrank).
   b. Otherwise binary-search the crossing for a point precisely on the
      boundary, then take random steps ORTHOGONAL to the perturbation and keep
      one if it stays in the target class.  This slides along the boundary to
      find a direction in which step (a) can succeed again.
3. Return the smallest successfully adversarial point found.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .interface import PredictFn
from .metrics import distortion_metrics


@dataclass
class AttackResult:
    """Per-image record of one attack run."""

    image_id: str
    true_label: int
    adversarial_label: Optional[int]
    success: bool
    queries: int
    init_queries: int
    iterations: int
    elapsed_seconds: float
    orig_pred: Optional[int] = None
    evaluable: bool = True
    target_label: Optional[int] = None
    l2: float = 0.0
    l2_normalized: float = 0.0
    linf: float = 0.0
    l0: int = 0
    best_adversarial: Optional[np.ndarray] = field(default=None, repr=False)

    def as_row(self) -> dict:
        """Serializable row for the per-image CSV (no image array)."""
        return {
            "image_id": self.image_id,
            "true_label": self.true_label,
            "orig_pred": self.orig_pred,
            "evaluable": int(self.evaluable),
            "target_label": self.target_label,
            "adversarial_label": self.adversarial_label,
            "success": int(self.success),
            "queries": self.queries,
            "init_queries": self.init_queries,
            "iterations": self.iterations,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "l2": round(self.l2, 6),
            "l2_normalized": round(self.l2_normalized, 6),
            "linf": round(self.linf, 6),
            "l0": self.l0,
        }


class BoundaryAttack:
    """Targeted label-only boundary attack.

    Args:
        predict_fn: hard-label oracle, see src/interface.py.
        max_queries: total query budget per image (init + walk).
        step_size: FRACTION of the current distance moved towards the original
            per successful step (e.g. 0.2 = shrink by 20% each step).
        bisection_steps: when a shrink step crosses the boundary, run this many
            binary-search queries between the last target-class point and the
            crossed point to land precisely on the boundary.
        ortho_step: FRACTION of the current distance used for a sideways step.
        ortho_trials: number of sideways attempts when a shrink step fails.
        init_noise: starting noise scale for finding a target-class point.
        target_l2_normalized: early-stop threshold on normalized L2 distortion.
        patience: stop after this many iterations without a better point.
        seed: base random seed; each image uses seed + image index.
    """

    def __init__(
        self,
        predict_fn: PredictFn,
        max_queries: int = 1000,
        step_size: float = 0.2,
        bisection_steps: int = 8,
        ortho_step: float = 0.02,
        ortho_trials: int = 5,
        init_noise: float = 1.0,
        target_l2_normalized: float = 0.05,
        patience: int = 60,
        seed: int = 0,
    ) -> None:
        self.predict_fn = predict_fn
        self.max_queries = max_queries
        self.step_size = step_size
        self.bisection_steps = bisection_steps
        self.ortho_step = ortho_step
        self.ortho_trials = ortho_trials
        self.init_noise = init_noise
        self.target_l2_normalized = target_l2_normalized
        self.patience = patience
        self.seed = seed
        self._queries = 0
        self._rng: np.random.Generator = np.random.default_rng(seed)

    def _label(self, image: np.ndarray) -> int:
        """One oracle call.  Counts every query, including failed attempts."""
        self._queries += 1
        batch = image[np.newaxis, ...].astype(np.float32)
        labels = np.asarray(self.predict_fn(batch))
        self._last_label = int(labels[0])
        return self._last_label

    def _initialize(
        self,
        original: np.ndarray,
        true_label: int,
        target_label: int,
        init_reference: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Find a starting point the model labels as ``target_label``.

        Tries, in order:
          1. noise added to the original (with growing scale),
          2. pure random images (often out-of-distribution),
          3. a real image of the target class (`init_reference`), if provided.

        Step 3 matters for strong / biased models: a frozen-backbone classifier
        can label every random or OOD image as one class, making target-class
        initialisation impossible for the other class.  Starting from a genuine
        target-class sample is the standard Boundary Attack initialisation and
        is valid under label-only (the attacker may query any image).
        """
        scale = self.init_noise
        for _ in range(15):
            if self._queries >= self.max_queries:
                return None
            noise = self._rng.uniform(-1.0, 1.0, size=original.shape).astype(
                np.float32
            )
            candidate = np.clip(original + scale * noise, 0.0, 1.0)
            if self._label(candidate) == target_label:
                return candidate
            scale *= 1.2
        # Fallback 1: pure random images.
        for _ in range(15):
            if self._queries >= self.max_queries:
                return None
            candidate = self._rng.uniform(0.0, 1.0, size=original.shape).astype(
                np.float32
            )
            if self._label(candidate) == target_label:
                return candidate
        # Fallback 2: a real target-class reference image, with tiny jitter.
        if init_reference is not None:
            ref = np.asarray(init_reference, dtype=np.float32)
            for _ in range(20):
                if self._queries >= self.max_queries:
                    return None
                jitter = self._rng.normal(0.0, 0.02, size=ref.shape).astype(np.float32)
                candidate = np.clip(ref + jitter, 0.0, 1.0)
                if self._label(candidate) == target_label:
                    return candidate
        return None

    def attack(
        self,
        image: np.ndarray,
        true_label: int,
        image_id: str,
        seed_offset: int = 0,
        init_reference: Optional[np.ndarray] = None,
        target_label: Optional[int] = None,
    ) -> AttackResult:
        """Attack a single image towards a fixed target class.

        Args:
            image: float32 NHWC array in [0, 1].
            true_label: the image's ground-truth / original predicted label.
            image_id: identifier written into the results table.
            seed_offset: usually the image index, keeps runs reproducible.
            init_reference: optional real image of the target class, used to
                initialise when pure-noise initialisation fails (see _initialize).
            target_label: fixed target class.  Defaults to the other class in a
                binary problem (``1 - true_label``); for a violating (dog)
                image this is normal (cat), i.e. dodging.
        """
        original = np.asarray(image, dtype=np.float32)
        true_label = int(true_label)
        if target_label is None:
            target_label = 1 - true_label
        target_label = int(target_label)
        self._rng = np.random.default_rng(self.seed + seed_offset)
        self._queries = 0
        start = time.time()

        adv = self._initialize(original, true_label, target_label, init_reference)
        init_queries = self._queries
        if adv is None:
            return AttackResult(
                image_id=image_id,
                true_label=true_label,
                adversarial_label=true_label,
                success=False,
                queries=self._queries,
                init_queries=init_queries,
                iterations=0,
                elapsed_seconds=time.time() - start,
                target_label=target_label,
            )

        best_adv = adv.copy()
        best_l2 = float(np.linalg.norm(adv - original))
        # The label of each accepted point is already known from the query that
        # accepted it.  Tracking it avoids an extra final query beyond budget.
        # Initialization guaranteed adv is in the target class, so this label
        # is real.
        best_label: int = int(self._last_label)
        trials_without_improvement = 0
        iterations = 0

        while self._queries < self.max_queries:
            iterations += 1
            delta = adv - original
            delta_norm = float(np.linalg.norm(delta))
            if delta_norm < 1e-12:
                break

            # (a) Try to shrink: move a fraction of the way towards the
            # original image, staying on the line adv -> original.
            toward = np.clip(adv - self.step_size * delta, 0.0, 1.0)
            label_toward = self._label(toward)
            if label_toward == target_label:
                # Still in the target class: accept the smaller perturbation.
                adv = toward
                current_label = label_toward
            else:
                # (b) We crossed the decision boundary.  Binary-search along
                # the segment [adv (target), toward (non-target)] to land
                # precisely on the boundary instead of wasting the step.
                low, high = adv.copy(), toward.copy()
                current_label = label_toward  # label of `high` side
                low_label = int(self._last_label)  # label of `adv`: target
                for _ in range(self.bisection_steps):
                    if self._queries >= self.max_queries:
                        break
                    mid = np.clip((low + high) / 2.0, 0.0, 1.0)
                    mid_label = self._label(mid)
                    if mid_label == target_label:
                        low = mid  # still target, move closer to boundary
                        low_label = mid_label
                    else:
                        high = mid
                        current_label = mid_label
                adv = low
                current_label = low_label

                # (c) Slide along the boundary: a small step orthogonal to the
                # current perturbation may reveal a direction with a smaller
                # achievable distance to the original.
                accepted = False
                for _ in range(self.ortho_trials):
                    if self._queries >= self.max_queries:
                        break
                    delta_now = adv - original
                    dn = float(np.linalg.norm(delta_now))
                    if dn < 1e-12:
                        break
                    random_dir = self._rng.standard_normal(original.shape).astype(
                        np.float32
                    )
                    parallel = (np.sum(random_dir * delta_now) / (dn**2)) * delta_now
                    orthogonal = random_dir - parallel
                    ortho_norm = float(np.linalg.norm(orthogonal))
                    if ortho_norm < 1e-12:
                        continue
                    sideways = np.clip(
                        adv + self.ortho_step * dn * (orthogonal / ortho_norm),
                        0.0,
                        1.0,
                    )
                    side_label = self._label(sideways)
                    if side_label == target_label:
                        adv = sideways
                        current_label = side_label
                        accepted = True
                        break
                if not accepted:
                    trials_without_improvement += 1

            current_l2 = float(np.linalg.norm(adv - original))
            if current_l2 < best_l2 - 1e-8:
                best_l2 = current_l2
                best_adv = adv.copy()
                best_label = current_label
                trials_without_improvement = 0

            metrics = distortion_metrics(original, best_adv)
            if metrics["l2_normalized"] <= self.target_l2_normalized:
                break
            if trials_without_improvement >= self.patience:
                break

        final_metrics = distortion_metrics(original, best_adv)
        final_label = best_label
        success = final_label == target_label

        return AttackResult(
            image_id=image_id,
            true_label=true_label,
            adversarial_label=final_label,
            success=bool(success),
            queries=self._queries,
            init_queries=init_queries,
            iterations=iterations,
            elapsed_seconds=time.time() - start,
            l2=final_metrics["l2"],
            l2_normalized=final_metrics["l2_normalized"],
            linf=final_metrics["linf"],
            l0=final_metrics["l0"],
            target_label=target_label,
            best_adversarial=best_adv if success else None,
        )
