# ILCA tactical simulator — architecture and engineering plan

**Version:** 1.0 · 20 August 2026
**Audience:** coding agents and the engineers directing them
**Status:** build specification. No implementation code is included by design — this document defines contracts, boundaries, staging and acceptance criteria. Implementers choose the code.

---

## 0. How to use this document

Sections 1–3 are **binding specifications**. An agent implementing a component must satisfy the stated contract, parameter provenance and non-goals; where the spec says a value is a *calibration target*, the agent must expose it as a named parameter with a documented default and must not hard-code it.

Section 4 is the **build order**. Each stage has a validation gateway with numeric, falsifiable criteria. **A stage is not complete until its gateway passes.** Do not begin a downstream stage on the strength of a nearly-passing gate; the gates exist because the failure modes in this project are silent.

Section 7 says which streams can run concurrently.

---

## 1. Fixed decisions

These are settled. An implementing agent should not relitigate them without explicit instruction.

| Decision | Value |
|---|---|
| Target boat | ILCA (single-handed dinghy, one-design). ILCA 7 rig primary; ILCA 6 as a parameter set. |
| Upwind action space | Discrete: `{HOLD, TACK, HIGH, LOW}` — modes are TWA offsets from VMG-optimum, resolved by the polar. |
| Downwind action space | Discrete, **not** a mirror of upwind: `{HOLD, GYBE, SOAK, HEAT, BY_THE_LEE}`. Designed separately. |
| Decision rate | ~1 Hz, event-triggerable. Physics substeps finer, inside the step. |
| Observation space | Sailor-legible. Categorical for genuinely discrete state; **continuous for any quantity whose threshold is a playbook output**. |
| Terrain | Enters as an expected-distortion map supplied as observation, so one policy generalises across venues. |
| Venues | Generic archetypes first. No named real venues until venue data exists. |
| Wind shadow | Derived from instantaneous aerodynamic force, not separately parameterised. |
| Lee-bow | Emergent from the circulation field. Never hand-coded. |
| Rules | Constrain the action space via masking, not only the reward. |
| Deliverable | A heuristic playbook with a scoring system, for a high-level amateur. Not a superhuman agent. |

**Two things explicitly out of scope for v1:** hydrodynamic wake/wash interaction between boats, and RRS "proper course" (rules 17, 18.4) — the latter requires an optimal-routing counterfactual and two competent tacticians disagree about it anyway.

---

## 2. System architecture

### 2.1 Engineering constraints

These are non-negotiable and they follow from the throughput analysis: a CPU-loop simulator is ~10³× too slow and will end the project.

1. **The simulator runs on the GPU, batched.** Target framework JAX. Every component in the hot path must be expressible as fixed-shape array operations under `vmap`/`scan`.
2. **No Python control flow in the hot path.** Branching is masking. Loops are `scan`. This applies especially to the rules engine, which is the component most likely to tempt an implementer into Python — it must not be.
3. **Pure functions, explicit state.** No hidden mutation, no module-level state, no RNG side effects. All randomness from explicit split keys.
4. **Fixed shapes everywhere.** Fleet size, wake history length and mark count are compile-time constants per configuration. Variable-length structures are padded with validity masks.
5. **Parameters and state are separate pytrees.** Parameters are static across an episode; state evolves. This separation is what makes calibration sweeps and sensitivity analysis cheap.
6. **Determinism.** Given a seed and a parameter set, a rollout must be bit-reproducible on the same hardware. This is a testing requirement, not a nicety — several gateways depend on it.

### 2.2 Layering and dependency rules

```
  playbook/        extraction, distillation, rule validation
  training/        agents, curricula, league, evaluation
  env/             episode assembly, reward, termination
  rules/           predicates, priority resolution, action masks
  obs/             observation encoder (the playbook's vocabulary)
  physics/         wind · performance · interaction · course
  core/            state types, geometry, RNG, config
  viz/             replay renderer (depends on core only)
  data/            ingest, calibration, golden sets
```

**Dependencies point downward only.** `physics` must not import `obs`; `obs` must not import `rules`; `rules` must not import `training`. The one rule that will be tested by reality: **the observation encoder must not import the wind model's internals.** It sees only what the environment exposes, which is what makes the observability constraints enforceable rather than aspirational.

`viz` depends on `core` alone and consumes serialised trajectories. It must never be importable from the hot path.

### 2.3 Repository conventions for implementing agents

- One component per package, each with a `README` stating its contract, parameters with provenance, and non-goals.
- Every parameter carries a provenance tag in its declaration: `MEASURED` (with citation), `FITTED` (with dataset), `ASSUMED` (with rationale), or `PLACEHOLDER` (must not survive to its stage gate). A CI check fails the build if any `PLACEHOLDER` remains in a component whose gate has passed.
- Property-based tests for all geometry and all rules predicates. Unit tests are insufficient for angle-wrapping and overlap logic; both will be wrong in ways unit tests miss.
- Every stage gate is implemented as an automated test suite that can be re-run. Gates are regression tests, not one-off sign-offs.
- Golden trajectories: a small set of frozen rollouts committed to the repo, re-checked in CI, so that unintended physics changes surface immediately.

---

## 3. Component specifications

### 3.1 Wind field

**Responsibility.** Given position(s) and time, return true wind direction and speed. Also expose the fields needed by the observation encoder's *noisy* channels, and the venue distortion map.

**Contract.** A pure function mapping `(params, state, positions[N,2], t) → (twd[N], tws[N])`. Must be `vmap`-able over both boats and parallel environments. Must additionally expose a *field sampler* over an arbitrary grid for the visualiser and for the observation encoder's "pressure to the left/right" channel.

**Construction.** A superposition of spatial Fourier modes advected with the mean flow, each mode carrying an independently drifting phase. This is chosen over frozen-field advection because frozen advection is the single most dangerous modelling error available here.

- **Spectrum.** Mode amplitudes drawn from a composite spectrum with an inertial (−2/3) and a mesoscale (−2) branch, per Larsén et al. (2016). Wavelengths sampled log-uniformly from ~100 m to ~20 km. Do **not** implement a spectral gap: the literature shows energy is continuous across the 5 min–1 h band and the classic gap is partly an artefact.
- **Decorrelation.** Each mode's phase performs a random walk whose variance is set so that mode coherence decays as `exp(-a·τ/T_k)`, with `T_k` the mode's advection period and `a` the wind-evolution decay parameter. Default `a = 1.5` (`MEASURED`, Chen et al. 2021, offshore). This single parameter controls how predictable "reading the water" is, and it must be swept.
- **Anisotropy.** Direction variance and speed variance are separately parameterised; do not assume isotropy. Site dependence is documented (Syed & Mann 2023).
- **Correlation length.** `L_dir`, the spatial decorrelation length of direction, is the **most important unknown in the project** and is unmeasured in the literature at race-course scale. Declare it `ASSUMED`, default derived from Davenport lateral decay (`c_y ≈ 12`, Wildmann et al. 2023), and build the sensitivity harness before anything depends on it. **Do not use the 100 m figure from Tagliaferri et al. — it is one to two orders of magnitude too short.**
- **Puff-veer.** Correlate gust amplitude with a small directional veer, active only in unstable/cold-advection configurations, magnitude 0–8° at full gust strength. Declare `ASSUMED`; marine lidar shows almost no veer available in the lowest 180 m over water.
- **Regime.** An explicit episode-level parameter selecting oscillating / persistent / mixed, implemented by biasing the mode spectrum and adding a slow trend term. The agent's access to this is a curriculum decision (S3, S6), not a physics decision.

**Venue distortion.** A family of 2D rasters `(Δdirection, speed multiplier)` indexed by base wind direction in ~10° increments, plus a coarse boat-relative sampling of the same map for the observation encoder. Generic archetypes to implement: open water; shore to one side parallel to the course axis; channel with land both sides; headland/island upwind of the course. Each archetype is a documented parameter set, not a claim about a real place.

**Non-goals.** No CFD in the loop. No real-venue claims. No vertical profile beyond what the interaction model needs.

---

### 3.2 Performance model (ILCA)

**Responsibility.** Map wind conditions, sailing mode and manoeuvre state to boat velocity.

**Contract.** Pure function `(params, boat_state, twd, tws, action) → boat_state'`. Must handle the transient states (mid-tack, mid-gybe) as part of the state, not as a special-cased branch.

**Components.**

- **Polar — generated from a published Laser-specific VPP, not from a downloaded table.** There is no authoritative published ILCA polar table; what circulates on forums and in routing-software libraries is of unknown provenance and must not be used. There *is* something better:

  - **Day (2017), "Performance prediction for sailing dinghies", *Ocean Engineering*** — a VPP built specifically for the Laser. Eight solved variables (speed, heel, TWA, **leeway**, rudder angle, TWIST, FLAT, SPILL) under five equilibrium constraints: longitudinal force, heel moment within the available righting-moment band, transverse force, yaw moment, and depowering bounds. Aerodynamics from ORC coefficient tables with FLAT/TWIST/SPILL depowering; hydrodynamics from measured tank data plus Keuning & Verwerft side force and yaw. Includes an explicit crew hiking and righting-moment model, baselined on an 80 kg sailor. **Reimplement this as the polar generator.**
  - **Day & Nixon (2014), "Measurement and prediction of the resistance of a Laser sailing dinghy", *IJSCT*** — the measured hydrodynamics underneath it. Kelvin Hydrodynamics Laboratory, 0.48:1 scale, displacements 150/160/170 kg (70/80/90 kg crew), 2–9 kn, level plus bow-down and stern trim conditions. Total uncertainty ~0.5%. Use this directly. **Do not substitute the Delft series** — the paper demonstrates it underestimates residuary resistance by over 8% at 4 kn and underestimates weight sensitivity by more than a factor of three for this hull.

  **Method.** Run the VPP offline across the `(TWA × TWS)` grid, ship the resulting table, and interpolate at runtime. The polar is then *generated by a published, class-specific, validated method* rather than asserted. Tag as `FITTED` with the two citations, not `PLACEHOLDER`.

  **Known weakness, and it is in the worst possible place.** Day's VPP is validated as very accurate upwind — predictions lie close to measured data across TWA 42–60° at 12 kn, with maximum VMG around TWA 40–46° at 9 kn — but it **under-predicts downwind speed**, which the author attributes to surfing and crew kinetics being unmodelled. For an ILCA, downwind is exactly where planing, surfing and by-the-lee live, and where gate choice and the soak/heat trade are decided. Treat the downwind branch of the polar as the least trustworthy part of the entire v1 physics stack, correct it toward the measured data where possible, and carry its uncertainty explicitly into the S4 robustness sweep.

  **Cross-check data.** Binns et al. (2002) published full-scale Laser polars at 9 and 12 kn TWS; Clark (2014) instrumented a Laser with GPS and anemometry (stated uncertainties: 0.5 kn boat speed, ±1.1 kn wind speed, ±3° direction upwind). Both are used as validation sets by Day and both are available without collecting new data.
- **Modes.** `HIGH`/`NORMAL`/`LOW` are TWA offsets from the VMG-optimal angle (starting values −3°, 0, +4°, all `ASSUMED`), with the resulting speed read from the polar. **The offsets must produce a genuine, correctly-signed VMG penalty.** If they don't, the S3 behavioural gate will catch it.
- **Downwind bimodality.** ILCA downwind is not a mirror of upwind. The optimal angle shifts dramatically between displacement/soaking and planing, and by-the-lee is a distinct mode with its own polar branch. Implement as a genuinely bimodal downwind polar, not a single-peaked curve. **This is a correctness requirement, not a refinement — it changes gate strategy.**
- **Speed dynamics.** First-order relaxation toward target speed with *asymmetric* added mass for acceleration versus deceleration (Philpott et al. 2004). A single value makes boats recover from tacks unrealistically fast.
- **Manoeuvre cost — derive it, do not fit it.** No published calibration of tack loss against conditions exists for any boat, and Day's VPP is steady-state, so it offers nothing here. With no GPS data available for v1, fitting is not an option, and a hand-tuned constant penalty is the worst choice available — it removes exactly the decision structure the playbook is supposed to capture.

  Instead, **derive the manoeuvre from the force model**: integrate the loss through a scripted turn using the same aerodynamic and hydrodynamic forces that drive the steady solution, with a rudder-angle and turn-rate profile as the control. Keuning, Vermeulen & de Ridder (2005) give a generic 4-DOF manoeuvring formulation whose coefficients derive from hull and sail-plan parameters without tank testing, and it was validated on three full-scale yachts (turning circles within 5%). Adopt that structure, driven by the Day/Day-&-Nixon force models.

  This makes tack cost an *output* of the physics rather than a tunable, which is the same principle as §3.3's wake derivation and it earns the same benefit: the strong non-linearity in TWS (a good ILCA roll tack is cheap in light air and expensive in breeze) emerges rather than being asserted.

  Residual free parameters — turn-rate profile, crew-movement timing, added-mass asymmetry — remain `ASSUMED`. Elicit plausible ranges from two or three ILCA coaches, and **sweep them at S4** rather than pretending they are known.
- **Technique factor.** A per-boat, per-episode scalar multiplying achievable speed, representing sailor skill (hiking, roll technique, kinetics). Without it the agent learns tactics that assume exact speed parity, which never happens. Distribution parameters are `ASSUMED`; sample from a realistic spread for the target fleet quality.

**Leeway — required, and structurally significant.**

The boat's track through the water differs from its heading by the leeway angle. This is not a fidelity refinement; three things in this project depend on it.

- **It is what makes `HIGH` mode cost the right amount.** Modelled as a pure TWA offset with a polar speed lookup, pinching looks nearly free. In reality, pinching drops speed, the foil needs a larger angle of attack to hold the same side force, leeway increases, and the gain over ground is much smaller than the heading change suggests. **Omit leeway and the agent will pinch too readily, and the playbook will tell amateurs to point high — which is bad advice and a well-known way to lose races.** This is the single strongest reason to include it.
- **It sets the layline.** Laylines follow the track, not the heading. At 4–5° of leeway over a 1 nm beat that is >100 m of error, and "distance to layline" is a core observation channel whose thresholds are a headline playbook output. Overstanding is one of the top amateur errors the deliverable is meant to fix; computing laylines from heading corrupts it directly.
- **It carries technique into pointing.** ILCA leeway rises sharply with heel, because the daggerboard's effective span falls and induced drag climbs. Sailing flat reduces leeway and improves pointing — the most-coached point in dinghy sailing. This is the mechanism by which the technique factor should express itself, rather than as a bare speed multiplier.

**Construction.** Derive leeway from the same aerodynamic side force the interaction model already consumes: leeway angle scales as side force divided by (speed² × effective foil area), with effective area a function of board-down fraction and heel. This gives the force **three consumers** — boat dynamics, wake circulation, and leeway — which reinforces the rule that the force model is the single source of truth and none of these may be independently tuned.

Board-down fraction differs upwind and downwind and must be part of the state, not a constant.

**State representation.** The boat state must distinguish **heading**, **course through the water**, and (reserved for a later current model) **course over ground** as three separate quantities. Retrofitting this distinction later is expensive and error-prone; establish it now even though current is out of scope for v1.

**Consumers must pick the right one, and this will be got wrong at least once:**

| Consumer | Uses |
|---|---|
| Position integration | course through water |
| Layline geometry, mark approach | course through water |
| Sail force, apparent wind, wake orientation | heading |
| **Rules overlap predicate** | **heading** — the definition is a line abeam perpendicular to the *centreline*, not the track |

**Observability.** Do **not** expose leeway in the observation vector. An ILCA sailor has no instruments and cannot observe it directly; they perceive only its consequence — whether they lay the mark. Let it act on the world and let the agent read layline geometry.

**Non-goals.** No 6-DOF. No rudder-level control. No hydrodynamic wave modelling beyond a sea-state parameter entering the manoeuvre cost and speed. No explicit current in v1 (but the state must be shaped to accept it).

---

### 3.3 Interaction (wind shadow and bend)

**Responsibility.** Modify the wind seen by each boat according to the presence of the others.

**Contract.** Pure function `(params, fleet_state, wake_history, twd, tws) → (Δtwd[N], Δtws[N])`, evaluated only at boat positions. O(N²) at N≤40 is negligible; do not optimise it prematurely, but do keep it maskable so retired or padded boats contribute nothing.

**Construction — this is the component most likely to be built wrong.**

- **Derive circulation from force.** Bound-vortex strength follows from the instantaneous aerodynamic side force, rig height and apparent wind speed. The force is already computed by the performance model. **Do not expose wake strength as an independent tunable.** This is what makes the model automatically correct across the wind range: when the ILCA depowers in breeze, lift falls and the bend field shrinks without any special-casing.
- **Two components, different scalings.** The upwash/bend field scales with **lift**; the viscous deficit scales with **drag**. Drag does not fall when depowered and may rise from a flogging leech. The ratio of bend to blanket must therefore change across the wind range — this is the behaviour the model exists to reproduce, and it must be verified, not assumed.
- **Scale by rig height, never by LOA.** All published interaction models are for 15–25 m rigs. An ILCA's ~5 m rig sits entirely inside the surface shear layer and its water-surface image vortex is proportionally much closer, which materially suppresses the induced field. Non-dimensionalise everything by rig height.
- **Include the image system** in the water surface, and the heel-tilt of the vortex. Heel is large and variable in an ILCA and it is not a second-order effect here.
- **The wake must advect and deform, not stay attached to the emitter.** Maintain a fixed-length ring buffer of each boat's recent position, heading and force. For an observer–emitter pair, locate the historical emission state whose advected wake reaches the observer now. A wake rigidly attached to the emitter's stern is the failure mode that will look most obviously wrong to expert sailors, and it breaks as soon as either boat manoeuvres.
- **Lee-bow is emergent.** There must be no code path named for it. If the circulation field is right, lee-bow, safe-leeward and bad-lane all fall out of one mechanism. If it is hand-coded, the agent will learn the assumption and return it as a discovery.

**Calibration status.** Every geometric constant here is `ASSUMED`. There is no full-scale field measurement of a sailing yacht's wake deficit in the published literature, and nothing at all for dinghies. The S5 gate depends on the trials data in §5.

---

### 3.4 Course and marks

**Responsibility.** Course geometry, leg sequencing, mark rounding, start and finish lines.

**Contract.** Static course spec (mark positions, gate widths, line endpoints, leg sequence) plus per-boat progress state. Expose to the observation encoder: distance and bearing to the active mark, leg progress fraction, and layline geometry for the current wind.

**Requirements.** Windward/leeward with a leeward gate is the primary configuration. Gate width, course axis and leg length are randomised per episode within documented bounds. Mark zone radius is three hull lengths and must be computed from the boat's own length, not hard-coded.

**Laylines must be computed from course through the water, not heading** (see §3.2). The true tacking angle is the sum of both heading TWAs *and* both leeway angles, and leeway itself varies with conditions — so the layline is condition-dependent, not a fixed geometric construction. Expose the layline calculation as a single shared function; if two components compute laylines independently they will disagree.

---

### 3.5 Observation encoder

**This is the playbook's vocabulary. Its design determines what the deliverable can say.**

**Contract.** Pure function `(env_state, boat_index, rng_key) → observation`. Takes an RNG key because several channels are deliberately noisy. Must not access wind-model internals — only the environment's exposed interface.

**Design rule.** Categorical where the state is genuinely discrete; **continuous wherever the threshold is what the playbook should be telling you.** Pre-binning a quantity like shift magnitude destroys the deliverable: the best extractable rule becomes "tack when headed", which every sailor already knows.

**Categorical channels**

| Channel | Values |
|---|---|
| Current lane | clean / dirty / lee-bowed |
| Lane after tacking (counterfactual) | clean / dirty / lee-bowed |
| Tack | port / starboard |
| Leg phase | upwind / downwind / approach |
| Regime (curriculum-dependent) | oscillating / persistent / unclear |

**Continuous channels**

| Channel | Unit | Note |
|---|---|---|
| Shift magnitude, signed | degrees vs running mean | not a lifted/headed boolean |
| Distance to layline | boatlengths, signed | negative = overstood |
| Leverage vs fleet centroid | metres cross-track | the most important tactical variable |
| Leverage vs leader | metres cross-track | diverges from the above late in the leg |
| Leg progress | fraction | a shift near the mark is worth almost nothing |
| Fleet position | fraction of fleet ahead | drives risk attitude |
| Cross-course pressure gradient | knots | noisy channel |
| Boat speed, heel proxy | — | own-boat state |

**Fleet channels — two distinct families, kept separate.**

*Positional/risk:* fraction of fleet left and right; fraction ahead by ladder rung; **cross-track spread of the fleet** (a split fleet and a packed fleet call for opposite responses at the same leverage); leverage against centroid and against leader.

*Wind inference:* heading differential between left and right thirds; **speed differential left and right, as a separate channel from heading** — a different observation calling for a different response, routinely conflated by sailors; rate of change of both.

All fleet channels must be binned by along-track band (ahead / abeam / behind) and proximity-weighted. A boat 500 m behind carries almost no information about your wind, and a boat rounding the leeward mark will otherwise contaminate the upwind signal.

**The counterfactual channel needs an explicit horizon.** "Would tack into a clean lane" is a short forward rollout, not a point evaluation — the tack takes time and the boat emerges elsewhere in a wake field that has also moved. Fix the projection horizon, expose it as a parameter, and document it. The discrepancy between the agent's counterfactual and a sailor's estimate is itself playbook material later.

**Noise model — mandatory, not optional.** Channels a sailor cannot reliably observe must be corrupted before the agent sees them. Give the agent clean access to "more pressure left" and it will learn a policy no human can execute, and the failure will be invisible until human validation.

#### Remote wind sensing — model it as a sampling process, not as truth-plus-noise

Do **not** implement this as the true field with Gaussian noise added. Implement three distinct sensing modalities, each with its own spatial kernel, its own failure modes and its own provenance. This produces the right *correlation structure* — a sailor is systematically better informed about the side of the course they have boats on, and about the side the sun favours — which additive noise cannot reproduce. The information asymmetry between local and remote wind is the entire reason the beat is a decision problem; get it wrong in either direction and the deliverable fails.

**Modality A — water appearance.**

- Senses **pressure only**. Wind direction is essentially not readable from water texture; do not let this channel carry direction.
- Effective range is a function of **eye height (~1 m for an ILCA, hiking)**, sea state, base wind speed and bearing relative to the sun. At low eye height the water is viewed almost edge-on, so resolvable texture area collapses with distance far faster than geometry alone suggests. A dinghy sailor reads perhaps a few hundred metres where a keelboat afterdeck reads considerably further; declare the range parameter `ASSUMED` and calibrate by survey (see gate).
- **Sun bearing matters and is directional.** Readability differs between the left and right sides of the course for a given sun azimuth and course axis. This is a real effect sailors exploit, it is cheap to model, and it creates an asymmetry the playbook can quantify.
- **Sea state gates it hard.** In chop, puff texture is indistinguishable from wave texture, and from a dinghy you only get a view at all from a wave crest. In flat light air it is highly reliable. Above roughly 18–20 kn the whole surface is dark and the channel carries nothing.
- **Failure mode is a detection threshold plus false positives, not Gaussian error.** Small anomalies are simply not seen; wave texture generates spurious detections in chop. Model both.
- Output: coarse pressure-anomaly estimate over a few angular sectors ahead, with an explicit per-sector confidence.

**Modality B — boats to windward.**

- Senses **pressure** (from heel, spray, bow wave) and **direction** (from the heading of boats on your own tack). Same-tack boats are far more informative about shift than opposite-tack boats; weight accordingly.
- **Angular resolution is the binding constraint on the direction read.** Estimating a 5° heading difference on a boat 300 m away from a metre of eye height is hard. Model as heading-estimate noise growing with distance, plus a resolution floor below which a shift is undetectable.
- Estimate quality improves with the number of boats sampled — roughly as the square root of the count within the sector. A lone boat is weak evidence; a group is strong.
- **Tag every sample with where it came from.** Expose "the group at bearing X, range Y is lifted Z°", not a scalar "fleet lifted right", so the agent can learn advection delay rather than treating displaced information as current. Per §3.5's fleet channels, bin by along-track band.
- Boats also give **relative bearing drift**, which is the single most reliably perceived quantity available to a sailor and should be a low-noise channel.

**Modality C — own boat.**

- Near-perfect local wind sense: heading at constant trim, heel, speed, feel. Zero range.
- **This channel must be much better than A and B.** That asymmetry is what generates the tactical problem.
- **Compass is a configuration parameter, and it has a direct consequence for the deliverable.** With a compass the sailor gets a quantitative heading readout and can measure shift magnitude; without one they are estimating. A playbook rule of the form "tack when headed more than 6°" is only executable by a sailor carrying a compass. Decide this deliberately, record it, and state it in the playbook's preamble.

**Calibration and sweep.** These parameters get their own sensitivity sweep alongside `L_dir`. Too generous and the agent behaves as though it holds a wind map, producing an inexecutable playbook; too harsh and it ignores remote information entirely, producing a playbook that says nothing about reading the course. Both failures are silent without the ablation in the gates below.

**Opportunity.** Because A and B have separate provenance, the simulator can quantify *when each dominates* — flat water versus chop, light versus breeze, sparse versus dense fleet, favourable versus unfavourable sun. "Sail your own boat or watch the fleet" is a long-running argument in coaching with no numbers attached to it. This is a plausible novel playbook chapter and it exists only because the sensing is modelled as sampling rather than as noise.

**Non-goal.** Per-boat observation vectors. Aggregate statistics give permutation invariance and fleet-size invariance for free; per-boat vectors are order-dependent, fixed-width, and destroy legibility.

---

### 3.6 Rules engine

**Responsibility.** Determine right-of-way, produce a graded compliance score, and mask non-compliant actions.

**Architecture — copy the COLREGs pattern, not the sailing literature.** No working geometric implementation of RRS Part 2 exists publicly; the transferable prior art is Krasowski & Althoff's temporal-logic formalisation and its safe-RL successor. Three layers:

1. **Predicate layer.** Pure geometric predicates over the fleet state: on-port/starboard, overlap (with the leeward-point abeam line, perpendicular to centreline), clear-astern/ahead, in-zone, converging, contact-possible. Property-tested, no rule semantics.
2. **Priority resolution.** A statechart encoding RRS precedence. Section C rules *change* Section A/B obligations rather than adding to them, so a flat rule set is wrong. Emit both the governing rule and a **graded compliance score** rather than a boolean — Woerner et al.'s degrees-of-compliance approach is the right import, because "room" has no numeric threshold anywhere in the rulebook.
3. **Action masking.** With four discrete actions this is nearly free: mask `TACK` when it would breach rule 13, mask modes that would fail to keep clear. Masking is what makes rules constrain learning rather than merely penalise it.

**Stateful elements that implementers get wrong.** Overlap **latches**: rule 18.2(b) freezes the overlap state at the moment the first boat reaches the zone, and that state persists as geometry changes. Overlap is therefore a state-machine variable in the environment state, not a pure function of the current frame. At low decision rates a transient overlap the rule cares about can be missed — sample the predicate layer at the physics substep rate, not the decision rate.

**Scope for v1.** Implement 10, 11, 12, 13, 14 (simplified), 15, 16, 18 (zone and mark-room), 31. **Exclude "proper course" (17, 18.4).** Approximate "keep clear" with a distance-offset proxy in the spirit of the America's Cup 2 m keep-clear border, scaled to hull length — and treat the proxy as an *alert threshold*, documented as an approximation, not as a faithful reading of the definition.

**Validation asset.** The World Sailing Case Book and the two Call Books are an authoritative oracle but are **not machine-readable** and are not a drop-in test set: facts are narrative, diagrams are images, and roughly half the corpus turns on procedure or unobservable intent. Budget one to three hours per scenario to hand-author, target a curated golden set of 40–80, and state explicitly that the team authored the encoding.

---

### 3.7 Environment and reward

**Contract.** Standard step/reset over batched state, with all randomness from split keys.

**Reward.** Two regimes, and the transition between them is a real design event:

- **Single boat (S3):** time-to-finish with potential-based shaping on progress toward the next mark. Dense, easy.
- **Fleet (S6 onward):** **place-based.** A time-based reward in a fleet teaches time-trialling with obstacles, not racing. Covering, leverage management and risk-taking exist only because finishing position is what is scored.
- **Rules (S7):** infringement penalties modelled as the sport models them (turns, or DSQ), so the agent learns the true risk/reward of a marginal call. That risk/reward structure is exactly what the playbook needs to encode.

**Non-goal.** Do not add auxiliary shaping terms for tactical behaviours you expect to see. If the agent needs to be told to cover, the reward is wrong or the observation is missing something.

---

### 3.8 Agents and training

**Policy.** Small. Discrete four-action head over a low-dimensional observation. Recurrence only where the curriculum withholds regime information (S6+). Resist parameter count — the throughput analysis shows the env, not the network, is the constraint, and a small net keeps distillation tractable.

**Curriculum.** Ordered as: single boat one beat → full course → two boats with collision penalty → fleet → right-of-way observable but only collision-penalised → rules penalised and masked → start. **Rules are introduced as a constraint that sharpens, never as an objective bolted on at the end.**

**Opponents.** Scripted → self-play → population with historical snapshots. This progression is orthogonal to the curriculum and carries more design risk than the stage list does. Maintain heterogeneous opponents throughout, partly to prevent the herding pathology in §3.5's fleet channels.

**Cross-check requirement.** For the reduced single-boat problem, an exact dynamic-programming solution must be maintained alongside the RL agent as a permanent regression test. This is the strongest validation available anywhere in the project and it exists only because the action space is discrete — do not let it lapse.

---

### 3.9 Playbook extraction

**Pipeline shape** (from Schut et al. 2025, adapted):

1. **Candidate generation.** Threshold rules and decision lists over the observation vocabulary. Because the action space is discrete and the observation small, direct distillation is viable here where it would not be for continuous control — VIPER's fidelity numbers put readable trees within reach for discrete low-dimensional problems and out of reach for continuous ones.
2. **Contrast sets.** Schut's method needs negatives from an MCTS tree; you have none. Manufacture them by counterfactual rollout from the same state with perturbed action sequences. **Treat this as the central engineering task of the extraction layer**, not an afterthought.
3. **Filters, applied in order.**
   - *Novelty* — does it differ from established doctrine?
   - *Teachability* — operationalised as "does a naive student agent's behaviour change measurably after k examples". This filter rejected 97.6% of candidates in chess. **Build it first**; it is what prevents shipping a document of true, useless observations.
   - *Observability* — **a third filter this project needs and chess did not.** A rule conditioned on state a sailor cannot perceive from the deck is not teachable however well extracted. Verify against the noisy observation channels, not the true state.
   - *Robustness* — see below.
4. **Delivery format.** A chess prototype is a glanceable static position; a sailing prototype is a multi-minute trajectory with a responding opponent. You will need animated replay *and*, unlike Schut, natural-language statement of the rule. Expose the trade-off structure, not just the recommendation: the Go evidence is that showing moves taught professionals almost nothing and showing reasoning taught a lot.

**Robustness filter — the one that protects the whole project.** Every candidate rule must be re-evaluated across at least five independently parameterised environment models (wind correlation length, decay parameter, interaction constants, polar, manoeuvre cost). A rule whose *sign* changes across plausible parameterisations is a simulator artefact, and it will otherwise pass novelty (humans don't do it), pass teachability (a student picks it up fast), read as a striking discovery, and be worthless or harmful on the water.

**Advice framing.** Optimise recommendations for a fallible human continuing with their own policy, not for the optimal continuation. Narayanan et al. found this beats optimal-play advice at every rating below 2000 — which is precisely the target user.

---

### 3.10 Visualisation

Not optional and not last. You cannot debug a sailing agent you cannot watch, and the S1 expert-review gate depends on it.

**Contract.** Consumes serialised trajectories; never imported by the hot path. Log the wind field's *seed and parameters*, never the field itself — a full 2D field per timestep is gigabytes.

**Minimum viable:** top-down schematic; marks with zone circles; start line; laylines; scaled hull outlines with an exaggeration control (at true scale on a 1 nm course the boats are invisible); trails; **ladder rungs** (the sailor's native frame for who is winning); wind field rendered as *anomaly* from the course mean — absolute direction looks uniform and tells you nothing.

**Later:** rules-state overlay showing right-of-way per pair and zone entry; wake/bend contours; and a policy inspector showing action probabilities and value estimates. Watching what the policy *thinks* is more diagnostic than watching the boats.

---

### 3.11 Reserved for future work — tidal flow and sea state

Both are **out of scope for v1** and both are spatially varying fields that modify achievable VMG across the course. Neither may be retrofitted cheaply unless the hooks below exist from the start. This section is therefore binding on v1 even though the components are not built.

#### Tidal flow

**Why it is not a small addition.** A cross-course current gradient is frequently a larger effect than the wind gradient, and it changes three things at once: course over ground, layline geometry, and — the one implementers miss — **the wind the boat actually experiences**. A boat sails in the water frame, so the operative wind is wind-over-ground minus the local current vector. A 1 kt current in a 10 kt breeze is a material apparent shift, and it is the mechanism behind lee-bowing the tide.

**Consequence for v1:** the performance model must be structured to take **wind over water**, with the current subtraction happening in exactly one documented place. With zero current this is an identity operation and costs nothing; without it, adding current later means finding and fixing every consumer.

**It enters the observation differently from wind.** Current is largely deterministic and forecastable — a sailor knows it from a tidal atlas before the start. So it belongs with the **venue distortion map as prior briefing knowledge**, not as a noisily sensed channel like §3.5's modalities. The observable residual (mark lean, water past a mark, transit bearings) is a small, separate, low-noise channel.

**Note on priority.** For real-venue playbooks this may deserve promotion ahead of other work. Unlike wind at race-course scale — where the governing parameter is unmeasured — tidal flow at this scale is well modelled and well understood, and it is squarely within Oceanum's existing capability. It is plausibly the highest-value venue-specific layer available, and the cheapest to make trustworthy.

#### Sea state

v1 carries sea state as a **scalar** entering manoeuvre cost and boat speed. The future component makes it a **field**: significant height, period and direction varying across the course with fetch, depth, sheltering, and wind-against-tide interaction.

**Why it matters disproportionately for an ILCA.** A 4.2 m boat in 1 m chop is a qualitatively different problem from a 12 m boat in the same water. Three effects, all larger than for a keelboat:

- Speed loss and increased leeway upwind.
- **Mode preference inverts** — in waves you foot rather than pinch, which directly changes the value of the `HIGH`/`LOW` actions and therefore changes playbook thresholds.
- **Downwind the polar changes shape entirely**, because waves enable surfing and planing. The soak/heat/by-the-lee trade is wave-dependent, not just wind-dependent.

Wind-against-tide steep chop is both the strongest case and the one that requires current and sea state together.

#### Hooks required in v1

1. **One field-sampler interface for all environmental fields.** Wind, current and sea state are the same operation: sample a spatially varying quantity at boat positions at time *t*. Define the protocol now and implement wind against it. Current and sea state then slot in without touching any consumer.
2. **Sea state must already be sampled per boat position**, even though the sampler returns a constant in v1. Changing a scalar parameter into a field later is invasive; changing a constant-returning sampler into a real one is not.
3. **Course over ground reserved in the boat state** (§3.2) — already required.
4. **Wind-over-water as the performance model's input**, per above.
5. **Layline calculation centralised in one shared function** (§3.4) — already required; it must later account for current, and duplicated layline logic will silently disagree.
6. **Reserved observation slots** for briefed current (set and drift, and cross-course gradient) and for cross-course sea-state variation. Declare them; leave them unpopulated.

The discrete action space survives both additions unchanged — lee-bowing the tide and footing in chop are mode and tack choices, not new actions. No redesign of §3.5's vocabulary is anticipated.

---

## 4. Staged rollout and validation gateways

### S0 — Throughput harness

**Build.** Batched env skeleton with stub dynamics; benchmark rig; seeding and determinism infrastructure; CI.

**Gate.**
- ≥10⁶ boat-steps/s aggregate on the target GPU at ≥2048 parallel envs with stub dynamics.
- Bit-reproducible rollouts across repeated runs with the same seed.
- <5% run-to-run throughput variance.

**Failure response.** Below 3×10⁵ steps/s, **stop and rearchitect.** Do not proceed hoping to optimise later. This is the go/no-go on the entire approach.

---

### S1 — Wind field

**Build.** §3.1 in full, plus the sensitivity harness and the visualiser's field renderer.

**Gate.**
- Eulerian spectrum matches the composite target within a factor of 2 across 10⁻³–10⁻¹ Hz.
- Direction standard deviation over 15-minute windows falls within 4–17° across the stability configurations.
- Two-point lateral coherence at 200 m and 1 km within 25% of Davenport with `c_y ≈ 12`.
- **Lagrangian decorrelation:** coherence of a 5-minute feature advected 2 km at 10 kt is 0.22 ± 0.08. *This is the gate that catches a too-frozen field.*
- Sensitivity harness sweeps `L_dir` over ≥1 decade and reports downstream effects.
- Three experienced sailors watch animated fields and report no gross artefacts; median plausibility ≥4/5.

**Failure response.** If the Lagrangian criterion fails high (too coherent), everything downstream will over-reward reading the water. Fix before proceeding.

---

### S2 — ILCA performance model

**Build.** §3.2, from published sources only. **No GPS data is available for v1**, which materially weakens this gate — see the compensation note below.

**Gate — achievable without new data collection.**
- VPP reimplementation reproduces Day (2017)'s reported behaviour: maximum upwind VMG at TWA 40–46° at 9 kn TWS, and predicted speeds close to measured across TWA 42–60° at 12 kn.
- Polar agrees with **Binns et al. (2002)** published full-scale Laser polars at 9 and 12 kn TWS within the stated measurement uncertainty upwind. Downwind disagreement is *expected* — quantify and document it rather than tuning it away silently.
- Hull resistance reproduces **Day & Nixon (2014)** measured drag-area curve across 2–9 kn, including the hump around 6.5 kn and the onset of planing. Delft-series substitution explicitly rejected and the rejection documented.
- Crew-weight sensitivity is of the published order: a 10 kg change produces a time delta of roughly a minute over a one-hour race at the extremes of the wind range.
- **Leeway:** solved as an equilibrium variable per Day's formulation (including the zero-lift hull drift term), not bolted on. Upwind values in the 3–6° band when powered up, rising when underpowered or heeled; approximately zero on a run.
- Sailing flat versus heeled produces a pointing difference in the expected direction and of a magnitude two ILCA coaches judge plausible.
- Downwind mode transitions (soak → planing → by-the-lee) occur in TWS bands two experienced ILCA sailors judge correct.
- Manoeuvre model derived from the force model, not hand-tuned; turning behaviour sanity-checked against the Keuning et al. validation envelope.
- No `PLACEHOLDER` parameters remain; every parameter is `MEASURED`, `FITTED` or `ASSUMED` with rationale.

**Compensation for the weakened gate.** Without GPS data, three things cannot be validated at S2: absolute beat time, tack cost against reality, and the downwind polar. **These three must therefore be promoted to first-class members of the S4 robustness sweep** — a playbook rule whose threshold is not stable under perturbation of the downwind polar or the manoeuvre cost is not shippable, regardless of how good it looks. This is the honest trade: validation deferred becomes robustness required.

Two GPS-free checks worth adding opportunistically: published event tracking analytics for ILCA fleets give course-over-ground tacking angles without any data collection, and Portsmouth Yardstick ratings give an independent check on overall speed scale relative to other classes.

---

### S3 — Single boat, one beat *(critical stage)*

**Build.** Env, observation encoder, discrete actions, PPO agent, **and the exact DP solution of a reduced version.**

**Gate.**
- On the reduced problem (coarse grid, two actions, spatially uniform Markov wind), exact value iteration converges and the RL policy achieves **≥98% of DP-optimal expected time**.
- RL and DP tack decisions agree on **≥90% of visited states**.
- On the full problem, RL beats both a fixed-threshold "tack on N° header" heuristic and a fixed-side strategy, with the margin reported per regime.
- **Behavioural traps:** with no fleet present, the agent selects `HIGH`/`LOW` in <5% of steps (they are strictly VMG-negative in isolation — if it uses them, the polar or the mode offsets are wrong); 90th-percentile overstand distance <1 boatlength.
- **Water-sensing channel (Modality A):** detection range for a given puff amplitude, in flat water and in chop, is judged plausible by 3–5 experienced ILCA sailors surveyed independently.
- **Sensing ablation, three arms reported:** perfect remote wind, modelled sensing, no remote wind. Modelled must sit meaningfully between the other two. If modelled ≈ perfect, the noise is too weak and the resulting playbook will be inexecutable; if modelled ≈ none, it is too strong and the playbook will say nothing about reading the course.
- The agent's reliance on the water channel is measurably conditioned on readability — higher in flat water and light air, near-zero above ~18 kn. If it is not, the channel is inert and something upstream is wrong.

**Failure response.** DP disagreement above 10% means the RL is learning something other than the task. Do not proceed — debug against the exact solution, which is the whole reason it exists.

---

### S4 — Playbook extraction v1 *(kill gate)*

**Build.** The full extraction pipeline against the single-boat policy. Deliberately early: prove the pipeline while it is cheap.

**Gate.**
- Extracted rule set of ≤15 rules achieves **≥95% of the neural policy's in-sim performance**.
- **Robustness:** across ≥5 independently parameterised environment models, every threshold retains its sign and its magnitude varies by ≤30%. **The swept parameters must include the three that S2 could not validate without GPS data — downwind polar shape, manoeuvre cost, and absolute speed scale — alongside wind correlation length, evolution decay and the sensing-model parameters.** Report per-rule sensitivity, so it is visible which rules rest on which unvalidated assumption.
- Two coaches, given only the rules and no explanation, can state whether they agree and why.
- Teachability filter is implemented and its rejection rate reported.

**Kill criterion.** If thresholds flip sign across plausible wind parameterisations, **the playbook does not exist as currently posed.** Stop, return to the wind model and the data acquisition workstream, and do not build fleet, rules or start machinery on the assumption it will resolve itself. This gate exists to fail cheaply in month three rather than expensively in month eighteen.

---

### S5 — Two boats and interaction

**Build.** §3.3, wake history, two-boat env.

**Gate.**
- Opposing-tack crossing reproduces the published sign and rough magnitude: leeward boat gains substantially, windward boat approximately neutral, effect decayed by ~4 boatlengths. *Most of the near-field effect must be an apparent-wind-angle shift, not a speed deficit* — a model that only subtracts wind speed fails this gate.
- Bend/blanket ratio changes across the wind range in the direction §3.3 requires, verified by sweep.
- Wake persists in space after the emitter tacks away (i.e. it advects rather than following the boat).
- Trained two-boat agent exhibits covering and lee-bowing without any reward term or code path naming them.
- Against trials data once available: deficit and bend within the measured envelope.

---

### S6 — Fleet and fleet observations

**Build.** Aggregate fleet channels, place-based reward, population self-play.

**Gate.**
- **Fleet-size generalisation:** a policy trained at 12 boats loses <5% mean finishing position when evaluated at 30.
- **Herding diagnostic:** ablating the fleet wind-inference channel against ground truth shows a positive, reported performance gap (the channel is informative) *and* the policy's side choice does not collapse onto fleet-majority following when tested against scripted opponents.
- Risk behaviour is position-conditioned: measurably more variance-seeking when behind. (Compare against the ~63% match-racing result, but do not expect the number to transfer — fleet payoffs are a distribution, not a binary win.)
- Noisy-channel ablation: performance with noise-free distant observations is reported alongside noisy, to quantify how much the policy depends on information a sailor lacks.
- **Boats-to-windward channel (Modality B):** the agent extracts measurable value from same-tack windward boats — performance degrades when the channel is removed — and extracts more from a group than from a single boat, confirming the count-dependent quality model is active.
- **Advection learning:** the agent's response to a displaced observation is lagged appropriately rather than immediate, verified by injecting a synthetic shift at a known range and measuring response timing against advection time.
- **Modality dominance is characterised** across flat/choppy, light/breeze and sparse/dense fleet configurations — the input to the "read the water or watch the boats" playbook chapter.

---

### S7 — Rules

**Build.** §3.6, plus the hand-authored golden set. The rules engine can be built and tested independently of the RL from early in the project — see §7.

**Gate.**
- ≥90% agreement with the golden set on the Part-2-geometry subset, with disagreements individually analysed and documented.
- Zero rule 13 or rule 18 breaches by the trained agent across 10⁴ simulated races (masking works).
- Rules-trained tactics differ measurably from rules-free tactics — if they don't, the rules are not binding and something is wrong.
- Predicate layer passes property-based tests, including the overlap-latching semantics and transient overlap at substep resolution.

---

### S8 — Start

**Build.** Start sequence, line geometry, OCS, recalls, a dedicated start policy with its own action space, handed off at the gun.

**Gate.**
- OCS rate <3%.
- Front-row rate and first-cross-tack lane quality both exceed a scripted baseline.
- A start playbook chapter extracts and passes the S4 robustness criterion.

---

### S9 — Human validation

**Build.** A sim-based evaluation harness usable by human sailors.

**Gate.**
- Within-subject A/B with N ≥ 20 high-level amateurs, playbook versus control, on held-out scenarios, powered for the expected effect size and pre-registered.
- Measured improvement on held-out scenarios, not on the scenarios used to derive the rules.
- Only on passing the above: on-water follow-up.

**Note.** The chess precedent's n=4, no-control, agreement-as-outcome design is the weakest link in the paper being copied. Plan to do better rather than inherit it.

---

## 5. Parallel data acquisition workstream

Long lead times. **Start at project start**, not when a gate demands it.

1. **ILCA GPS and instrument data** — **not available for v1**, so S2 proceeds from published sources (Day 2017; Day & Nixon 2014; Binns et al. 2002; Clark 2014) and the three unvalidatable quantities are pushed into the S4 sweep. This remains the highest-value acquisition for v2: boat speed, heading and enough tacks across wind bands to replace the derived manoeuvre-cost model with a fitted one, and to fix the downwind polar. Cheapest sources, in order: published event tracking analytics (no collection required), squad and club training sessions, then dedicated instrumented sessions.
2. **Two-boat ILCA interaction trials** — blocking for the S5 measured-envelope criterion. Two instrumented boats sailed in prescribed relative positions across a grid of lateral separation × downwind separation × relative bearing, at two or three wind strengths. Two days on the water would produce more measured dinghy interaction data than the entire published literature contains.
3. **Race-course wind data** — the highest-value acquisition in the project and the one with the longest lead time. The spatial correlation length of wind direction at 0.5–5 km over water is unmeasured and it is the parameter that determines whether leverage decisions are real. WindSight IQ-class scanning lidar data, or an equivalent deployment, is worth more than any amount of modelling sophistication.
4. **Fleet tracking as a natural experiment** — free and large-N. Estimate each boat's speed and heading anomaly as a function of its position relative to every boat upwind. Noisy, but it is a second independent line of evidence on the interaction model.

---

## 6. Risk register

| Risk | Signal | Response |
|---|---|---|
| CPU-bound simulator | S0 gate | Rearchitect. Non-negotiable. |
| Wind field too coherent | S1 Lagrangian gate | Fix before anything depends on it. |
| Playbook rules are simulator artefacts | S4 robustness gate | **Kill gate.** Stop and revisit the wind model. |
| Rules bolted on late | Tactics unchanged at S7 | Prevented by the curriculum ordering; if it happens, retrain from S6. |
| Herding in self-play | S6 diagnostic | Population diversity, scripted opponents, heterogeneous policies. |
| Agent uses information sailors lack | S6 noisy-channel ablation, S4 observability filter | Recalibrate noise to ILCA eye height; re-extract. |
| Interpretability forecloses novelty | Accepted by design | Conscious trade: quantifying known doctrine is most of the value for this user. |
| Distillation loses too much | S4 95% criterion | If unmet, the observation space is too coarse — revisit before adding fidelity elsewhere. |

---

## 7. Concurrency plan

**Critical path:** S0 → S1 ∥ S2 → S3 → **S4** → S5 → S6 → S7 → S8 → S9.

**Independent streams, start immediately:**

- **Visualisation** — depends only on `core` and the trajectory format. Required *by* the S1 gate, so it must lead, not follow.
- **Rules engine and golden set** — needs only boat kinematics, not the wind model, the interaction model or the RL. Buildable and fully testable in parallel from week one, which matters because the golden set is slow manual work (1–3 hours per scenario).
- **Data acquisition** — all four items in §5, from day one.
- **Extraction harness** — can be built against a stub policy before S3 completes; only the S4 gate needs a real one.

**Sequencing note.** S1 and S2 are independent of each other and should be assigned to different agents. Everything from S3 onward is genuinely serial, because each stage's gate depends on the previous stage's model being trustworthy.

**Agent allocation.** One agent per component package, with the contracts in §3 as the interface between them. The dependency rules in §2.2 are what make parallel agent work safe: an agent that respects its package boundary cannot break another's gate.
