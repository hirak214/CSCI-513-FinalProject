---
title: "Formally Specified and Falsification-Tested Search and Rescue with a Heterogeneous UAV Swarm"
subtitle: "CSCI 513 Autonomous Cyber-Physical Systems, Fall 2026: Final Project Report"
author:
  - Team Member 1
  - Team Member 2
  - Team Member 3
  - Team Member 4
  - Team Member 5
date: "December 2026"
---

<!-- DRAFT STATUS (remove before submission). Drafted by the report agent (an AI agent; see the AI-use
declaration). Every number in Section 6 and in the abstract is a num-tag filled by stats_check --fill (see
docs/report/README.md) from these sources: matrix=results/matrix.csv, falsify=results/falsification.csv,
falsify_prefix=results/falsification_prefix/falsification.csv, falsify_cex=results/falsification_counterexamples.csv,
falsify_nodrift=results/falsification_nodrift.csv, detector=results/detector_test.csv,
modes=swarm/experiments/fitted/mode_comparison.csv. All tags were filled on 2026-12-06 from the held-out
matrix (45 runs). Items marked TODO need a team decision or a file that does not exist yet. Author names are
placeholders. Figures 07a, 08a and 08b are checked through their sidecars: report-check verifies the figure CSV hash and
every recorded input that exists on disk (stale if an input changed). -->

## Abstract

Unmanned aerial vehicles (UAVs) can search a disaster area faster than ground teams, but a team of drones that
searches on its own must also be safe and must keep working when a drone or the radio fails. We study a
heterogeneous swarm of three camera scouts and one coordinator drone that searches a simulated post-disaster map
for people. Scouts run a person detector trained on real aerial search-and-rescue images (HERIDAL) on simulated
camera frames, turn each detection into a ground position with a covariance from the camera model and the
estimated pose, and send these tags over a lossy, delayed radio. The coordinator fuses tags into victim tracks
with calibrated confidence, splits the map into balanced sweep regions, assigns confirmation visits, detects
failed scouts by heartbeat timeout and reassigns their work. Every drone filters its velocity through a control
barrier function to keep apart from its neighbours. Safety and liveness requirements (separation, no-fly zones,
coverage by a deadline, failure detection, reassignment, and recovery after a radio blackout) are written in
Signal Temporal Logic (STL), monitored with quantitative robustness on every run, and falsification-tested by
minimising robustness over scenario, fault and radio parameters with a Tree-structured Parzen Estimator (TPE),
against uniform random search at equal budget. In <!--num:matrix.n_runs-->45 held-out simulated missions over
three map sizes and three failure levels, the separation and NFZ specifications held with positive robustness
in <!--num:form2.pass_pct-->100.0 % of runs, and coverage of the reachable area reached 95 % by its deadline in
<!--num:pct(coverage_ok==1)-->100.0 % of runs. The failure-detection bound was violated in
<!--num:count_if(rho_detection<0 | failure_level=high)-->2 of the
<!--num:count(| failure_level=high)-->15 runs with a scout failure; in both, the scout failed during a radio
blackout, which no heartbeat detector can see. In a paired ablation with the same fault draws but no reassignment
(fitted sensor model instead of the detector), coverage by the fault deadline was lower in every one of the
<!--num:max(n_pairs | failure_level=high, map_size=all, variant=b0)@ablation_sum-->15 high-fault pairs (five
independent fault draws) and reached 95 % in only <!--num:max(pct_cov_ok | failure_level=high, map_size=all, variant=b0)@ablation_sum-->26.7 % of them.
Victim finding is the weak part: without faults, pooled victim
recall was <!--num:coord1.recall_pooled-->0.17 with a false-victim rate of
<!--num:coord1.false_victim_rate_pooled-->0.26, far below the detector's recall on real photos (below).
Falsification found counterexamples for
<!--num:count_if(n_falsified>0 | method=tpe)@falsify-->2 of <!--num:count(| method=tpe)@falsify-->7
specifications with TPE and for <!--num:count_if(n_falsified>0 | method=random)@falsify-->2 with random search.
Before that final campaign, falsification on the same simulator had found two defects: a live scout came closer
than the separation limit to a failed scout flying uncontrolled, and a live scout was wrongly declared failed
after a blackout shorter than the heartbeat timeout. We fixed both (a braking-distance barrier function and a
grace period after any quiet gap in the radio link) and repeated the falsification with the same budget, which
found neither violation again. The person detector reaches an average precision at 0.5 box overlap (AP50) of
<!--num:mean(ap50_voc | split=test)@detector-->0.779 on the held-out real HERIDAL test photos, with recall
<!--num:mean(recall | split=test)@detector-->0.757 at the threshold chosen on the validation photos; we attribute the gap to the
simulated mission pipeline (rendering, confidence model and confirmation rules) rather than to the detector on
real images (Section 6.4). All other results are from simulation. We state which claims are formal (the meaning of a robustness value, replayable
counterexamples, the barrier-function invariant under its assumptions, connected search regions) and which are
only empirical evidence.

## 1. Introduction

### 1.1 Motivation

After an earthquake, flood or cyclone, the first hours decide whether trapped or injured people survive, and
searching large damaged areas on foot is slow. Small UAVs with downward cameras can cover ground quickly. Surveys
of UAV search and rescue (SAR) name person detection, path planning, task allocation and collision avoidance as
the core problems [1, 2]. Several drones cover an area faster than one, but a team brings problems that a single
drone does not have:

- **Uncertain perception.** A person seen from 40 m is a few dozen pixels long. Detectors miss some people and
  report clutter, and the ground position of a detection depends on the drone's own noisy pose.
- **Unreliable communication and hardware.** Radio links drop packets, add delay and black out. A scout can fail
  mid-mission, and its share of the area must still be searched.
- **Safety.** Drones share airspace, must keep a minimum distance from each other, and must stay out of no-fly
  zones (NFZs).

These requirements are temporal ("within 10 s of a failure being detected, its work is reassigned") and
quantitative ("never closer than 2 m"). Testing a few hand-picked missions says little about the many
combinations of map, fault time and radio quality the system can meet. Formal specification and falsification,
two core topics of this course, address this gap. A temporal-logic specification states the requirement
precisely. Its robustness says by how much a run satisfies or violates it. Falsification searches the scenario
space for the runs that come closest to a violation.

### 1.2 Problem statement

**World.** A rectangular map $W \subset \mathbb{R}^2$ (East-North-Up coordinates, metres) is divided into
10 m grid cells. $R$ is the set of *reachable* cells (not blocked by obstacles and connected to the launch
area); it is the denominator of coverage. The map contains NFZ polygons, obstacle blocks, an unknown set of
victims $V$ and an unknown set of distractor objects (debris, clothing) that look similar to people from above.

**Agents.** Four drones: three scouts $s_0, s_1, s_2$ at 40 m with nadir cameras, and one coordinator $c$ at
60 m without a camera task. Each drone knows only its *estimated* pose (GNSS, barometer and attitude, all
noisy).

**Inputs (available online).**

- The public scenario: map extent, NFZ polygons, obstacle and reachable cells, launch pads.
- Camera frames from each live scout, with the estimated camera pose.
- Radio messages, subject to loss, delay, range and blackout.
- Locally sensed position and velocity of drones within sensing range.

Victim and distractor positions and the fault schedule are not inputs.

**Disturbances (chosen by the environment).**

- Wind and navigation noise.
- Packet loss probability $\ell \in [0, 0.3]$ and mean radio delay.
- One blackout of the coordinator link.
- The failure of one scout at time $t_f$. In evaluation the scout stops transmitting and lands; in
  falsification only, it may instead keep flying silently.

**Outputs.**

1. A reported victim list $\hat V = \{(\hat x_i, \hat y_i, p_i)\}$, where $p_i \ge 0.5$ is the fused
   confidence that a person is at $(\hat x_i, \hat y_i)$.
2. The drones' trajectories.
3. A 10 Hz trace of the signals the specifications refer to (Section 4.9).

**Objectives.** Find as many victims as possible with few false reports, measured by recall and false-victim
rate after one-to-one matching of $\hat V$ to $V$ within 5 m. Image the reachable area quickly, measured by

$$
\mathrm{cov}(t) = \frac{\left|\{ r \in R : \mathrm{centre}(r) \in F_k(t') \text{ for some live airborne scout }
k,\ t' \le t\}\right|}{|R|},
$$

where $F_k(t')$ is the *true* ground footprint of scout $k$'s frame at time $t'$.

**Requirements** (formal versions in Section 4.9):

1. *Separation.* Every pair of airborne drones stays at least $d_{\min} = 2$ m apart.
2. *NFZ compliance.* No drone enters an NFZ.
3. *Coverage by deadline.* $\mathrm{cov} \ge 0.95$ by $T_{\max}$ in runs without faults, and by $1.5\,T_{\max}$
   in runs with faults. $T_{\max}$ is fixed per map size before evaluation.
4. *Failure handling.* A truly failed scout is declared failed within a bound derived from the radio
   parameters. Work held by a declared-failed scout is reassigned within 10 s. A scout is declared failed only
   if it truly failed.
5. *Communication recovery.* After a blackout ends, every live scout is heard again within 5 s and stays fresh
   (link age at most 2 s) for 10 s.

The course sets no pass rate for this project (`docs/TARGETS.md`), so we report how much each run satisfies or
violates each requirement rather than declare a pass/fail bar. The registered scope is three scouts and one
coordinator, simulation only, with open-source tools.

## 2. Background

### 2.1 Geometry and estimation

**Pinhole camera.** A pixel $(u, v)$ defines a viewing ray $K^{-1}[u, v, 1]^\top$ in the camera frame, where $K$
holds the focal length $f$ (pixels) and the principal point. Intersecting the ray, rotated into the world frame,
with the ground plane gives the ground position of the pixel. When the inputs (pose, attitude, pixel) are
uncertain with covariance $\Sigma_\theta$, first-order propagation gives the covariance of the output
$g(\theta)$ as $J \Sigma_\theta J^\top$, with $J = \partial g / \partial \theta$.

**Static fusion and association.** Repeated noisy measurements $z_i \sim \mathcal N(x, \Sigma_i)$ of a static
point are fused by the Kalman update (information-weighted average). A new measurement is gated to a track if
its squared Mahalanobis distance is below $\chi^2_{2,0.99} = 9.21$. Several measurements and tracks are matched
one-to-one by the Hungarian algorithm. <!-- TODO: add a verified reference for the Hungarian algorithm (Kuhn
1955) to references.bib. --> Binary evidence about whether a track is a person is accumulated in log-odds,
$l = \log\frac{p}{1-p}$, where independent evidence adds.

**Control barrier functions (CBFs).** For dynamics $\dot p = v$ and a safe set $\{h(p) \ge 0\}$, any control that
keeps $\dot h \ge -\gamma h$ with $\gamma > 0$ keeps the set forward invariant. By the comparison lemma,
$h(t) \ge h(0) e^{-\gamma t} \ge 0$. A CBF safety filter solves, at each step, a quadratic program (QP) for the
velocity closest to the desired one that satisfies this constraint. Wang, Ames and Egerstedt [30] give safety
barrier certificates for collision-free multi-robot teams with double-integrator dynamics and bounded
acceleration. There, $h$ is chosen so that $h \ge 0$ means the robots can still brake to a stop before the safety
distance, so the invariant respects the acceleration limit. Our final filter uses this braking-distance form
(Section 4.7).

### 2.2 Signal Temporal Logic and robustness

STL [3] specifies properties of real-valued signals:

$$
\varphi ::= \mu(x) \ge c \mid \neg\varphi \mid \varphi_1 \wedge \varphi_2 \mid \Box_{[a,b]}\varphi \mid
\Diamond_{[a,b]}\varphi \mid \varphi_1 \,\mathcal U_{[a,b]}\, \varphi_2 .
$$

The robust (quantitative) semantics [4] assign to a trace $x$ a value $\rho(\varphi, x, t)$:

- $\rho(\mu \ge c, x, t) = \mu(x(t)) - c$;
- conjunction takes the minimum and negation flips the sign;
- $\Box_{[a,b]}$ takes the infimum over the window and $\Diamond_{[a,b]}$ the supremum.

Robustness is *sound*: $\rho > 0$ implies that $x$ satisfies $\varphi$, and $\rho < 0$ implies that it violates
$\varphi$. Its magnitude bounds the size of a perturbation (in sup-norm) that cannot change the verdict [4]. We
also use the derived operators $\mathrm{rise}(\psi)$ and $\mathrm{fall}(\psi)$, which hold at the sample where
$\psi$ becomes true or false. Monitoring algorithms and tools are surveyed in [5]. We use RTAMT [6], which
implements offline and online robust monitors [7].

### 2.3 Falsification

Falsification treats the closed-loop system as a black box $x = \mathrm{sim}(\theta)$ over parameters
$\theta \in \Theta$ and solves $\min_{\theta \in \Theta} \rho(\varphi, \mathrm{sim}(\theta))$. Any $\theta$
with negative robustness is a counterexample. S-TaLiRo introduced robustness-guided falsification for hybrid
systems [8]. PSY-TaLiRo brings it to Python [9]. Black-box safety validation methods are surveyed in [10], and
tools are compared yearly in the ARCH-COMP falsification category [11]. We compare the Tree-structured Parzen
Estimator (TPE), a sequential model-based optimiser, with uniform random sampling at equal simulation budget.
<!-- TODO: add verified references for TPE (Bergstra et al. 2011) and Optuna to references.bib. -->

### 2.4 Related work

**Multi-UAV SAR systems.** Several systems search with multiple UAVs:

- Scherer et al. built an autonomous multi-UAV SAR system with on-board person detection [12].
- LSAR coordinates several UAVs for SAR missions [13].
- Maza et al. report field experiments in multi-UAV coordination for disaster management [14].
- Bayesian search places the search effort where the posterior probability of the target is highest [15].

These systems evaluate missions empirically. To our knowledge, none states the fault-handling behaviour as
temporal-logic requirements and falsifies them.

**Task allocation and coverage.**

- Multi-robot task allocation is classified in [16].
- Market-based and consensus-based auctions are surveyed and developed in [17] and [18].
- Boustrophedon decomposition [19] and the broader coverage literature [20] underlie our sweep plans.
- DARP [21] balances areas between robots with weighted assignment and inspired our partition step.

**Fault tolerance.**

- ALLIANCE [22] reallocates tasks when teammates fail.
- Heartbeat timeouts are unreliable failure detectors in the sense of Chandra and Toueg [23]: they cannot tell a
  crashed process from a slow link. This is also the limitation we find in Section 4.6.

**STL for drones and falsification of autonomy.**

- STL has been used to synthesise multi-drone controllers [24] and in model predictive control [25].
- Falsification methods have been applied to the UxAS multi-UAV autonomy system [26].

We use STL for monitoring and falsification, not for synthesis.

**Aerial person detection.** HERIDAL [27] is a dataset of real aerial SAR images with labelled people. Our
detector is a YOLO-family model [28] trained with Ultralytics [29].

## 3. Solution Overview

![System architecture. Simulator (left), onboard scout and coordinator software (top), and offline formal
reasoning and evaluation (bottom). Ground truth is read only by the scorer and the monitor.](figures/architecture.png){width=100%} <!--fig:static-->

The system has four parts (Figure 1):

1. **Simulator** (`swarm/sim`).
   - Generates a scenario from a real LINZ aerial orthophoto, with NFZs, obstacles, victims and distractors.
   - Runs point-mass dynamics with wind at 20 Hz and adds navigation noise.
   - Renders nadir camera frames with real person crops (from a HERIDAL crop pool disjoint from the
     train/val/test photos) composited onto the orthophoto.
   - Simulates the radio channel and the scheduled faults.
   - Writes a 10 Hz trace of every signal the specifications use.
2. **Scout software** (one copy per scout). Runs the detector on each frame, geotags detections, groups repeated
   detections of the same object into a *look*, and sends one tag per look with a calibrated confidence. Follows
   its sweep plan through the CBF filter.
3. **Coordinator software.** Fuses tags into victim tracks and keeps the coverage map. Partitions the remaining
   work and sends plans. Assigns confirmation visits. Monitors heartbeats and replans when a scout times out.
4. **Offline formal reasoning and evaluation** (`swarm/formal`, `swarm/experiments`). Computes the STL robustness
   of every specification on every trace, runs falsification campaigns, scores victims, and checks every number
   in this report against the result files.

**Truth isolation.** Perception and coordination never read ground truth. Truth (victim positions, true poses,
the fault schedule) is written to a side channel. Only the scorer and the monitor's `truly_failed` signal read
it.

**Assumptions and constraints.**

- Flat ground at the orthophoto height.
- Neighbour position and velocity are sensed locally, without noise, within 50 m.
- At most one scout failure per run.
- Everything runs on one laptop CPU; the detector runs on ONNX Runtime.
- Simulation only; no hardware.

## 4. Methods

### 4.1 Geotagging with uncertainty

For a detection centre $(u, v)$, the scout computes the ray $d_c = K^{-1}[u, v, 1]^\top$. It rotates the ray into
the world frame, $d_w = \hat R_{wb} R_{bc} d_c$, using its estimated attitude $\hat R_{wb}$ and the fixed camera
mount $R_{bc}$. It then intersects the ray with the ground:

$$
s = \frac{-\hat z}{d_{w,z}}, \qquad g(\theta) = \hat p_{xy} + s\, d_{w,xy}.
$$

The covariance combines first-order propagation of position, altitude, attitude and pixel noise with a timing
term:

$$
\Sigma_{xy} = J\, \mathrm{diag}(\sigma_\theta^2)\, J^\top + \sigma_t^2\, \dot g \dot g^\top .
$$

The noise parameters are those of the simulator's sensor model:

- GNSS 2.12 m per axis (Gauss–Markov, time constant 60 s);
- barometer 0.5 m;
- roll and pitch 1°, yaw 2°;
- pixel 3 px;
- timing 20 ms.

The camera is 1280×960 px with a 62.4° horizontal field of view ($f = 1057$ px), so the ground sample distance
at 40 m is about 3.8 cm/px.

<!-- TODO(results): the geotag Monte Carlo check (coverage of the 95 % ellipse and median error) has no CSV
source yet; add it as a tag once swarm/perception writes its check to a results CSV. Do not type it. -->

### 4.2 Looks and confidence calibration

One person stays in view for several frames, so the scout associates detections across frames:

- Mahalanobis gate (9.21) and Hungarian matching.
- Each look is fused with the static Kalman update.
- A look is closed when its object leaves view, or after a maximum duration.
- A closed look becomes one *tag*: position, covariance, number of detections, and a confidence.

The confidence comes from a calibration map fitted on tuning seeds only. It maps look statistics to the
probability that the look is a person. The map is an L2-regularised logistic regression (Platt-style scaling) on
three features of a look: the logit of its mean detector score, its hit ratio (detections divided by frames in
which the object was in view), and the logarithm of its number of detections
(`swarm/perception/calibration.py`). It is fitted by `swarm/experiments/fit_perception.py` on the looks of
simulated missions on tuning seeds 0–4 (small and medium maps, no faults). A look is labelled a person when a
true victim lies within 5 m of its estimated position. <!-- TODO(ref): Platt scaling (Platt 1999) is not in
docs/research/references.bib; add a verified entry or keep the description without a citation. -->

### 4.3 Tag fusion at the coordinator

Incoming tags are gated against existing tracks (9.21) and matched by the Hungarian algorithm. Matched tags
update the track by the Kalman rule. Unmatched tags start new tracks.

Tags from the same scout share a slowly varying GNSS bias, so they are not independent. Tags from one scout
separated by less than 120 s are therefore grouped: within a group the position is not over-tightened, and the
evidence is not counted as independent.

Confidence is kept in log-odds, clamped to $[-6, 6]$:

- a track is *reported* when its fused probability reaches 0.5;
- it is *dismissed* below 0.15 and *settled* above 0.85;
- between those bounds it is a candidate for a confirmation visit (Section 4.5).

<!-- TODO-verify against swarm/coordination/tagstore.py: exact state names and the bias-group rule. -->

### 4.4 Balanced partition and sweep plans

Each live scout $k$ receives the reachable cells $c$ that minimise $d_k(c) + w_k$. Here $d_k$ is the shortest-path
distance on the grid of reachable cells from the scout's position, and the weights $w_k$ are adjusted until the
regions have similar size (in the spirit of DARP [21]).

**Claim (connected regions).** With consistent tie-breaking, every region is connected.

*Proof.* Let $c$ be assigned to $k$, and let $c'$ lie on a shortest path from $k$ to $c$, so
$d_k(c') = d_k(c) - d(c', c)$. For any other scout $j$, the triangle inequality gives
$d_j(c) \le d_j(c') + d(c', c)$. Hence

$$
d_j(c') + w_j \ge d_j(c) - d(c', c) + w_j \ge d_k(c) + w_k - d(c', c) = d_k(c') + w_k .
$$

So $c'$ is also assigned to $k$. Every cell of the region is therefore joined to the scout by a path inside the
region. $\square$

Each region is swept in boustrophedon lanes [19] spaced 30 m apart, so each lane images a 15 m half-width. Planned
waypoints keep at least 17 m from every NFZ. For two points 10 m apart that are both at least 17 m from a point $q$
of the NFZ, the parallelogram law gives a distance of at least $\sqrt{17^2 - 5^2} \approx 16.2$ m from $q$ to any
point of the segment between them. This holds for every $q$ in the NFZ, so the whole straight path keeps that
margin. The margin covers tracking and navigation error; it is not a proof of NFZ compliance, which the nfz
specification checks.

### 4.5 Confirmation visits

A track between the dismiss and settle thresholds whose confidence is at least 0.35 generates a confirmation
task: a visit at 25 m, where the person is larger in the image. Once the coordinator's map is fully covered, new
confirmation tasks are issued for at most 240 s; then the open visits finish and the coordinator declares the
mission complete (`swarm/coordination/params.py`). Tasks go to the scout with the lowest added path cost, and the result of the visit updates
the log-odds like any other tag.

### 4.6 Failure detection and its limits

Scouts send telemetry at 5 Hz, and the telemetry doubles as a heartbeat (`swarm/coordination/heartbeat.py`).
The coordinator declares a scout failed when nothing has been received from it for $\tau = 3$ s *and* at least
one other live scout was heard within the last 1 s. It then replans all unvisited cells and open tasks over the
live scouts. A declared scout that is heard again rejoins.

**Blackouts.** If every live scout is silent, the coordinator treats it as a link outage and declares nobody.
After the link returns it waits one more timeout (a grace period) before declaring anyone, so a live scout whose
first messages after the outage are lost is not declared failed. Since the fix described in Section 6.6, the same
grace period also follows any shorter quiet gap, that is, any interval in which no live scout was heard for more
than 1 s.

**Detection bound.** The last message from a failed scout was sent at or before the failure and arrives at most
$\bar\delta + 3j$ later, where $\bar\delta = 0.05$ s is the mean delay and $j = 0.02$ s the jitter. The
coordinator checks once per telemetry period. If the link works after the failure, the failure is therefore
declared by

$$
B = \tau + 1/f_{\text{tel}} + \bar\delta + 3j = 3.31 \text{ s}
$$

after it happens. This bound is derived from the radio model, and the detection specification checks it. It
assumes the failure is observable. A scout that fails during a blackout, or shortly before one, looks exactly
like a live scout behind a broken link, so it can only be declared about one timeout after the link returns. A
timeout cannot tell a crashed scout from a broken link [23]. We keep the detection specification as written, so
it is violated whenever a blackout hides a failure (Section 6.6).

**False declarations.** Outside blackouts, a live scout in range is wrongly declared failed only if
$\tau f_{\text{tel}} = 15$ consecutive messages are lost. With independent losses at rate $\ell$, this has
probability $\ell^{15}$ per window. The outage rule and the grace period keep blackouts from causing false
declarations; Section 6.6 shows the case that the first version of the grace rule missed.

### 4.7 Separation with a control barrier function

Each drone $i$ filters its desired velocity $v_{\text{des}}$ through a QP against every neighbour $j$ it senses
locally (`swarm/coordination/cbf.py`). Common to both versions below:

- $r_{\text{safe}} = d_{\min} + 3 = 5$ m;
- neighbour position and velocity come from local sensing within 50 m, not over the lossy radio;
- the drone takes full responsibility for each constraint and assumes each neighbour keeps its sensed velocity,
  which is the right assumption for a non-cooperative neighbour such as a failed scout;
- 3-D distances are used, so the 60 m coordinator layer does not constrain the 40 m scouts;
- a small right-hand bias breaks symmetric head-on deadlocks;
- the QP is solved exactly by active-set enumeration over the barrier rows, with SLSQP as a fallback, under the
  speed limits $\|v_{xy}\|_\infty \le 8$ m/s and $|v_z| \le 3$ m/s.

**First version: velocity barrier.** The original filter used the single-integrator barrier of Section 2.1:

$$
\min_v \|v - v_{\text{des}}\|^2 \ \ \text{s.t.}\ \ 2(p_i - p_j)^\top (v - v_j) \ge -\gamma\,(\|p_i - p_j\|^2 -
r_{\text{safe}}^2)\ \ \forall j,
$$

with $\gamma = 1$ s$^{-1}$, braking to $v = 0$ when the QP was infeasible. It is forward invariant only if the
drone's velocity *equals* the command. The simulated airframe tracks the command with a first-order lag of
$\tau_v = 0.6$ s and an acceleration limit $a_{\max} = 4$ m/s$^2$ (`swarm/sim/kinematics.py`), so at high closing
speed the filter approved commands the drone could not reach in time. Falsification found exactly this
(Section 6.6).

**Final version: braking-distance barrier.** Following Wang, Ames and Egerstedt [30], the controller now uses, for
each neighbour, with $\Delta p = p_i - p_j$, $n = \Delta p / \|\Delta p\|$ and $\Delta v = v_i - v_j$,

$$
h_j = \sqrt{2 a_b (\|\Delta p\| - r_{\text{safe}})} + n^\top \Delta v .
$$

$h_j \ge 0$ means that braking the closing speed at $a_b$ alone stops the pair before $r_{\text{safe}}$. The
constraint $\dot h_j \ge -k h_j$ (neighbour acceleration taken as zero) is linear in the drone's acceleration
$a_i$. The acceleration is mapped to a velocity command through the airframe model: a command $u$ held for one
control tick $\Delta t$ gives a mean acceleration $\kappa (u - v_i) / \tau_v$ with
$\kappa = (\tau_v / \Delta t)(1 - e^{-\Delta t / \tau_v})$, so each barrier row is again linear in $u$ and the
same QP applies. If the optimum needs more acceleration than $\kappa a_{\max}$, the command is moved toward the
least-acceleration command that satisfies every row until it is within the limit. If that is impossible, the
drone accelerates at its limit sideways, out of the most critical neighbour's relative path. This evasive fallback
is a heuristic and not part of the guarantee. Parameters: $a_b = 2.5$ m/s$^2$, $k = 1$ s$^{-1}$,
$\Delta t = 0.1$ s, so $\kappa a_{\max} \approx 3.68$ m/s$^2$ and about 1.2 m/s$^2$ is left for wind gusts. These
are design choices from the simulator's documented airframe model, not tuned values.

**Guarantee.** Assume:

- (A1) one neighbour, which keeps a constant velocity;
- (A2) exact and current sensed neighbour state, and an exact own velocity estimate;
- (A3) the airframe follows the first-order lag model with acceleration limit $a_{\max}$;
- (A4) disturbances (wind) need less than $\kappa a_{\max} - a_b$ of acceleration.

Then the constraint is always feasible (accelerating away at $a_b$ satisfies it when $h_j = 0$), $h_j$ stays
non-negative, and the separation stays at least $r_{\text{safe}}$ if it starts there. The separation robustness
is then at least $r_{\text{safe}} - d_{\min} = 3$ m.

**Where it can fail.** A1 fails with several neighbours (joint feasibility is not guaranteed) and when a neighbour
manoeuvres, for example a failed scout that turns back toward its launch pad; then only the evasive fallback
acts. A4 fails in strong gusts. The separation results in Section 6 are empirical evidence, not a proof.

### 4.8 Coordinator loop

At each tick the coordinator does the following:

1. Ingest received messages and update the link age per scout.
2. Fuse tags and update track states.
3. Update the coverage map from scout telemetry.
4. Declare timed-out scouts failed.
5. If membership changed, or the partition is stale, recompute partition and plans.
6. Create and assign confirmation tasks.
7. Send plans and tasks.
8. Log the trace signals.

### 4.9 Formal specifications

The nine STL specifications below are evaluated by RTAMT on every 10 Hz trace and cross-checked against an
independent numpy implementation of each. $T$ is the end of the trace. The exact formula strings are generated
by `swarm/formal/specs.py`.

| ID | Formula | Applies to |
|---|---|---|
| separation | $\Box\, \bigwedge_{i<j} \mathrm{sep}_{ij} \ge d_{\min}$ | all runs |
| nfz | $\Box\, \bigwedge_k \mathrm{sd}^{\text{NFZ}}_k \ge 0$ (signed distance) | all runs |
| coverage_tmax | $\Diamond_{[0, T_{\max}]}\, \mathrm{cov} \ge 0.95$ | no faults |
| coverage_fault | $\Diamond_{[0, 1.5 T_{\max}]}\, \mathrm{cov} \ge 0.95$ | low, high |
| reassign | $\Box\, \mathrm{orphan\_age} \le 10$ | high (vacuous without a timeout) |
| reassign_event | $\Box_{[0.1,T]}\, (\mathrm{rise}(\mathrm{fault\_det}) \to \Diamond_{[0,10]}\, \mathrm{orphans} \le 0.5)$ | high (cross-check) |
| detection | $\Box\, \bigwedge_k \mathrm{detect\_age}_k \le B$ | high |
| comms_recovery | $\Box_{[0.1,T]}\, (\mathrm{fall}(\mathrm{blackout}) \to \Diamond_{[0,5]} \Box_{[0,10]}\, \mathrm{link\_age\_max} \le 2)$ | low, high |
| no_false_failure | $\Box\, \bigwedge_k (\mathrm{declared}_k \to \mathrm{truly\_failed}_k)$ | all runs |

Design choices:

- **Age clocks.** Each bounded-response requirement also has an "age" form. For example, orphan_age is the time
  since work became orphaned. This turns the requirement into a simple invariant whose robustness is measured in
  seconds.
- **Scaled Boolean signals.** Boolean signals inside implications are scaled by 1000 and thresholded at 500, so
  the antecedent's robustness never clips the consequent's.
- **Windows start at 0.1 s.** The rise/fall windows start at 0.1 s because RTAMT's previous-sample operator is
  unbounded at $t = 0$.
- **Vacuity is reported separately.** A specification whose antecedent never fires (no timeout, no blackout) is
  flagged as vacuous, because its positive robustness says nothing about the behaviour.

### 4.10 Falsification

Falsification solves $\min_\theta \rho(\varphi, \mathrm{sim}(\theta))$ over the search space below. Each
evaluation is a full closed-loop run of the real simulator (`swarm.sim.engine.run_scenario`) with the real
coordination controller, on the small map. The falsification plug (`swarm/formal/sim_adapter.py`) differs from
the evaluation runs in one respect: it has **no perception at all**. Its `config()` sets `frames=False`, so no
camera frames are rendered and the detector never runs. Its controller factory
(`swarm.coordination.sim_adapter:make_controller`) wires no perception, so scouts send no tags, the coordinator
fuses no victim tracks and assigns no confirmation visits. Coverage (computed from the true camera footprints),
fault detection, reassignment, communication, separation and NFZ behaviour are those of the full controller.
Victim-related behaviour, including confirmation detours, is therefore not searched. Coverage specifications use
a falsification-only deadline of $T_{\max} = 240$ s for the small map, computed with the calibration rule of
Section 6.1 on the tuning seeds in this no-frames mode and fixed in the plug so that saved counterexamples replay
identically. Every run is monitored as a fault run, so coverage_fault uses $1.5\,T_{\max}$.

The searches are driven by PSY-TaLiRo [9]: random search is its uniform random optimiser, and TPE is Optuna's TPE
sampler wrapped as a PSY-TaLiRo optimiser (`swarm/formal/falsify.py`). A campaign counts as falsified when some
evaluation has robustness $\le 0$. Every evaluation is monitored against every specification and logged.
Scenarios use tuning seeds only; held-out seeds are refused. Every counterexample is replayed, and the replay is
required to produce a bit-identical trace. Each counterexample is then classified by root cause: controller,
simulator, specification, or fault model.

| Parameter | Range | Meaning |
|---|---|---|
| scenario_u | [0, 5) | which tuning scenario |
| kill_scout_u | [0, 3) | which scout fails |
| t_fail_frac | [0.1, 0.9] | failure time as a fraction of $T_{\max}$ |
| silent_drift_u | [0, 1] | at or above 0.5, the failed scout keeps flying silently |
| blackout_start_frac | [0, 1] | blackout start as a fraction of $T_{\max}$ |
| blackout_len | [0, 30] s | blackout length |
| pkt_loss | [0, 0.30] | packet loss probability |
| delay_s | [0, 1] s | mean radio delay |

**What a result means.**

- *A counterexample is a proof within the model.* It is a concrete, replayable parameter set whose trace
  violates the specification.
- *No counterexample is not a proof of correctness.* For uniform random search with $N$ independent samples and
  no counterexample, the Clopper–Pearson bound says that, with 95 % confidence, the falsifying fraction of the
  parameter space (under the uniform measure) is below $1 - 0.05^{1/N}$. That is about 1.5 % for $N = 200$. TPE
  samples adaptively, so no such bound holds for it.

<!-- TODO: add a verified Clopper–Pearson reference. -->

### 4.11 What is formal and what is empirical

| Claim | Status |
|---|---|
| Sign of robustness = verdict on that trace | formal (soundness of robust semantics [4]), for the 10 Hz sampled trace |
| A counterexample violates the specification | formal within the simulator model; replayed bit-identically |
| Search regions are connected | formal (proof in 4.4) |
| CBF keeps drones $\ge r_{\text{safe}}$ apart | formal under A1–A4 of Section 4.7 only; empirical in the simulator |
| Failure declared within $B$ | derived from the radio model, outside blackouts only; checked by the detection specification |
| No counterexample found | empirical; a probabilistic bound for random search only |
| Recall, coverage and pass rates | empirical, simulation only, finite seeds |

### 4.12 Novelty

To our knowledge, no earlier project combines all of the following:

- a heterogeneous scout–coordinator SAR swarm whose perception is trained and tested on real aerial SAR imagery;
- STL specifications of the fault-handling behaviour (detection bound, reassignment, communication recovery, no
  false failure) next to the usual safety properties;
- falsification over joint scenario, fault and radio parameters, compared with random search at equal budget,
  with every counterexample replayed and classified by root cause.

The components are standard. The contribution is the integration and the explicit split between formal and
empirical claims.

## 5. Implementation

| Component | Tool (version, as installed) |
|---|---|
| Language | Python 3.12.14 (RTAMT and PSY-TaLiRo do not import on 3.13) |
| Numerics, geometry | numpy 2.5.5, scipy 1.18.1, shapely 2.2.0 |
| Imagery | opencv-python-headless 5.1.0.95, tifffile 2026.11.26 (LINZ GeoTIFF tiles) |
| Detector training | Ultralytics 8.4.194, PyTorch 2.15.0 on Apple M4 Pro (MPS), separate venv |
| Detector inference | ONNX Runtime 1.32.0, CPU |
| STL monitoring | RTAMT 0.4.10, numpy reference implementation |
| Falsification | psy-taliro 3.2.0, optuna 5.1.0 |
| Plots, tests | matplotlib 3.11.2, pytest 9.2.0 |

PSY-TaLiRo runs every falsification campaign; Optuna supplies the TPE sampler (Section 4.10).

<!-- TODO(ref): ONNX Runtime and LINZ imagery have no entry in docs/research/references.bib; add verified
entries or keep them uncited. -->

**Code layout.**

- `swarm/sim`: simulator.
- `swarm/perception`: detector wrapper, geotagging, look tracker, sensor model, calibration.
- `swarm/coordination`: tag store, coverage, partition and planner, allocator, heartbeat, CBF.
- `swarm/formal`: specifications, monitor, falsification, replay.
- `swarm/experiments`: run matrix, metrics, scoring, plots, stats check.
- `swarm/interfaces.py`: shared message and configuration formats.
- `Makefile`: one target per step (`make check`, `calibrate`, `eval`, `falsify`, `demo`).

**Engineering challenges.**

1. *Stale neighbour state.* A research prototype showed that the CBF fails when neighbour states arrive over the
   lossy radio with about 1 s of staleness. Separation therefore uses locally sensed neighbours.
2. *Determinism.* Falsification and replay require bit-identical traces. All randomness is seeded per run, and
   the trace hash is identical across reruns and Python hash seeds.
3. *Monitor corner cases.* The 0.1 s window start, Boolean scaling and vacuity flags (Section 4.9) came from
   disagreements between RTAMT and the numpy reference on synthetic traces. Every specification is now checked on
   one satisfying and one violating synthetic trace (`make monitor-sample`).
4. *Compute budget.* A larger detector (YOLO11s) was projected to train for longer than the project's 8-hour
   limit, so we trained YOLO11n on 640 px tiles.
5. *No hand-typed results.* Every result number in this report is a tag that a script checks against the result
   files (`make report-check`).

## 6. Experimental Results

All results in this section are from simulation, except the detector test, which uses real HERIDAL photos.

### 6.1 Setup

**Run matrix.** <!--num:matrix.n_runs-->45 runs on <!--num:matrix.n_seeds-->5 held-out seeds (1001–1005), never
used for tuning. Seeds 0–4 were used for tuning, calibration and falsification.

**Maps.**

- small: 240×360 m;
- medium: 480×720 m;
- large: a 2×2 mosaic of LINZ tiles.

Each map has 20 victims, 20 distractors, 2 NFZs and 2 % obstacle cells.

**Failure levels.**

| Level | Packet loss | Blackout | Scout failure |
|---|---|---|---|
| none | 0 | none | none |
| low | 0.10 | 10 s | none |
| high | 0.30 | 30 s | one scout killed |

**Coverage deadline.** $T_{\max}$ is calibrated per map size on the tuning seeds as 1.1 × the slowest time to 95 %
coverage, rounded up to 10 s. It is fixed before the held-out runs. The calibrated values are:

- small: <!--num:max(t_max_s | map_size=small)-->240 s;
- medium: <!--num:max(t_max_s | map_size=medium)-->710 s;
- large: <!--num:max(t_max_s | map_size=large)-->2460 s.

Runs with faults have a deadline of $1.5\,T_{\max}$.

**Metrics.**

- Coverage at the deadline.
- Victim recall, precision and false-victim rate after Hungarian matching within 5 m. Pooled values sum matches
  over runs.
- Median geotag error of matched reports.
- STL robustness of every applicable specification.

**Falsification campaigns.** TPE and random search, each with a budget of <!--num:max(budget)@falsify-->200
simulations per campaign and up to <!--num:max(n_campaigns)@falsify-->3 campaigns per specification and method.

**Detector (real HERIDAL photos).**

- *Splits.* `training/heridal_prep.py` splits the HERIDAL train/val photos with seed 7 into a validation split,
  a crop pool for the simulator, and a training split, and keeps the official HERIDAL test photos as the test
  split. Train and validation photos without a labelled person are dropped.
- *Training.* YOLO11n, starting from the pretrained `yolo11n.pt` weights, trained on 640 px tiles cut from the
  training photos at native resolution (no downscaling), one class, 80 epochs (patience 15, all 80 ran), batch
  16, image size 640, seed 7, on the Apple M4 Pro GPU (`runs/heridal_y11n_t640/args.yaml`).
- *Inference on full photos.* Sliced inference with SAHI: each photo is cut into 640 px slices with 0.2 overlap
  at native resolution, so people appear at the scale the model was trained on, and the slice detections are
  merged with non-maximum suppression (`training/eval_person.py`).
- *Threshold.* The score threshold is the one with the best F1 on the validation split
  (<!--num:max(images | split=val)@detector-->95 photos with people), recorded in
  `runs/val_eval/threshold_choice.json` before the test split was evaluated:
  <!--num:max(score_threshold | split=test)@detector-->0.4085.
- *Test.* One evaluation on the <!--num:max(images | split=test)@detector-->101 HERIDAL test photos at that
  threshold. AP50 is the all-point (VOC) average precision at intersection-over-union 0.5.

**Perception settings (simulation, tuning seeds).** Two simulator and detector options were chosen on tuning
seeds before any held-out run (`swarm/experiments/fit_perception.py --compare-modes`,
`swarm/experiments/fitted/mode_choice.json`):

- *Detector mode.* `tiled` cuts each 1280×960 camera frame into 640 px tiles at native scale with 0.2 overlap (six
  tiles) and merges their boxes, as in the HERIDAL evaluation. `onepass` letterboxes the whole frame to 640 px in
  one pass, which halves the size of people in the image.
- *Person rendering.* `baked` pastes person crops into the orthophoto once per run, at the orthophoto's
  0.1 m/px, so people are exactly as soft as the ground. `camera` pastes them into every camera frame at camera
  resolution, so they are sharper than the ground around them.

All four combinations ran on tuning seeds 0–4 of the small map without faults, with the HERIDAL threshold above.
A detection and a true object are paired one-to-one when their boxes overlap with intersection-over-union of at
least 0.1 or the detection centre lies inside the true box. Frame recall counts victims whose centre is at least
20 px inside the frame. Frame precision is the fraction of detections paired with a victim, so detections of
distractors count against it.

Table: Detector mode and person rendering on tuning seeds (small map, no faults, simulation). Detector time is
the mean per frame with ONNX Runtime on the laptop CPU.

+---------------+-----------+------------------------------------------------------------------------+-------------------------------------------------------------------------------+----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------+
| Detector mode | Rendering | Frames                                                                 | Frame recall                                                                  | Frame precision                                                                  | Detector time (ms)                                                                  |
+===============+===========+========================================================================+===============================================================================+==================================================================================+=====================================================================================+
| tiled         | baked     | <!--num:max(frames| det_mode=tiled, sprite_mode=baked)@modes-->7824    | <!--num:max(frame_recall| det_mode=tiled, sprite_mode=baked)@modes-->0.219    | <!--num:max(frame_precision| det_mode=tiled, sprite_mode=baked)@modes-->0.186    | <!--num:max(det_ms_per_frame_mean| det_mode=tiled, sprite_mode=baked)@modes-->317   |
+---------------+-----------+------------------------------------------------------------------------+-------------------------------------------------------------------------------+----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------+
| tiled         | camera    | <!--num:max(frames| det_mode=tiled, sprite_mode=camera)@modes-->7812   | <!--num:max(frame_recall| det_mode=tiled, sprite_mode=camera)@modes-->0.537   | <!--num:max(frame_precision| det_mode=tiled, sprite_mode=camera)@modes-->0.389   | <!--num:max(det_ms_per_frame_mean| det_mode=tiled, sprite_mode=camera)@modes-->315  |
+---------------+-----------+------------------------------------------------------------------------+-------------------------------------------------------------------------------+----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------+
| onepass       | baked     | <!--num:max(frames| det_mode=onepass, sprite_mode=baked)@modes-->5472  | <!--num:max(frame_recall| det_mode=onepass, sprite_mode=baked)@modes-->0.038  | <!--num:max(frame_precision| det_mode=onepass, sprite_mode=baked)@modes-->0.152  | <!--num:max(det_ms_per_frame_mean| det_mode=onepass, sprite_mode=baked)@modes-->20  |
+---------------+-----------+------------------------------------------------------------------------+-------------------------------------------------------------------------------+----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------+
| onepass       | camera    | <!--num:max(frames| det_mode=onepass, sprite_mode=camera)@modes-->6369 | <!--num:max(frame_recall| det_mode=onepass, sprite_mode=camera)@modes-->0.207 | <!--num:max(frame_precision| det_mode=onepass, sprite_mode=camera)@modes-->0.491 | <!--num:max(det_ms_per_frame_mean| det_mode=onepass, sprite_mode=camera)@modes-->19 |
+---------------+-----------+------------------------------------------------------------------------+-------------------------------------------------------------------------------+----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------+

The choice rule recorded in `mode_choice.json` is the highest frame-level F1 (the harmonic mean of frame recall
and frame precision); detector time only had to let the evaluation finish in the available time. `tiled` with
`camera` rendering has the highest F1 of the four and is used in every held-out run
(`swarm/experiments/config.toml`, section `[perception]`). It has the highest recall but not the highest
precision, and tiling costs much more detector time per frame than one pass. The detector times were measured
while other jobs shared the machine, so they are indicative only. These are simulation numbers on tuning seeds,
used to make a choice; they are not reported results.

**Baselines.** For falsification, uniform random search at equal budget. For coordination, a no-reassignment
baseline (and a variant without failure-triggered replanning), run with the fitted sensor model instead of the
detector, on the same held-out seeds and fault schedules (Section 6.7). We did not run a single-drone baseline.

### 6.2 Detector on real aerial images

Table: Person detector on real HERIDAL photos at the validation-chosen threshold (not simulation).

+------------+------------------------------------------------+--------------------------------------------------+----------------------------------------------------+-----------------------------------------------------+--------------------------------------------------+----------------------------------------------+-------------------------------------------------------------+
| Split      | Photos                                         | People                                           | AP50                                               | Precision                                           | Recall                                           | F1                                           | Time per photo (s)                                          |
+============+================================================+==================================================+====================================================+=====================================================+==================================================+==============================================+=============================================================+
| validation | <!--num:max(images| split=val)@detector-->95   | <!--num:max(gt_boxes| split=val)@detector-->333  | <!--num:max(ap50_voc| split=val)@detector-->0.736  | <!--num:max(precision| split=val)@detector-->0.750  | <!--num:max(recall| split=val)@detector-->0.757  | <!--num:max(f1| split=val)@detector-->0.753  | <!--num:max(sec_per_image_mean| split=val)@detector-->1.08  |
+------------+------------------------------------------------+--------------------------------------------------+----------------------------------------------------+-----------------------------------------------------+--------------------------------------------------+----------------------------------------------+-------------------------------------------------------------+
| test       | <!--num:max(images| split=test)@detector-->101 | <!--num:max(gt_boxes| split=test)@detector-->337 | <!--num:max(ap50_voc| split=test)@detector-->0.779 | <!--num:max(precision| split=test)@detector-->0.792 | <!--num:max(recall| split=test)@detector-->0.757 | <!--num:max(f1| split=test)@detector-->0.774 | <!--num:max(sec_per_image_mean| split=test)@detector-->1.10 |
+------------+------------------------------------------------+--------------------------------------------------+----------------------------------------------------+-----------------------------------------------------+--------------------------------------------------+----------------------------------------------+-------------------------------------------------------------+

On the held-out test split, the detector reached an AP50 of <!--num:mean(ap50_voc | split=test)@detector-->0.779,
with precision <!--num:mean(precision | split=test)@detector-->0.792 and recall
<!--num:mean(recall | split=test)@detector-->0.757 at the threshold chosen on the validation split. The validation
row is the split the threshold was chosen on, so it is not an independent estimate. Even with every detection the
evaluation keeps, recall on the test photos reaches only <!--num:mean(max_recall | split=test)@detector-->0.843,
so some people are not found at any threshold. Time per photo is for
sliced PyTorch inference on the CPU in the evaluation script; the simulator instead runs an ONNX export of the
detector (`data/weights/heridal_y11n_640.onnx`) on 1280×960 camera frames (Section 6.1). These are the only
results in this report on real images.

<!-- Figure provenance: results/figures/07a_detector_pr.png.json records the sha256 of its figure CSV
(results/figures/csv/07a_detector_pr.csv) and of its inputs (runs/test_eval/metrics.json, runs/val_eval/metrics.json,
runs/test_eval/pr_curve.csv). All four matched the files on disk on 2026-12-06. make report-check now re-verifies these hashes on every run. -->
![Precision–recall curve of the person detector on the real HERIDAL test photos. The star is the test result at the threshold chosen on the validation split; the circle is the validation best-F1 point. Not simulation.](../../results/figures/07a_detector_pr.png){width=85%}

### 6.3 Coverage

Table: Coverage at the deadline by map size and failure level (held-out seeds, simulation).

+--------+--------+----------------------------------------------------------+---------------------------------------------------------------------+----------------------------------------------------------------------------+---------------------------------------------------------------------------+--------------------------------------------------------------------------+
| Map    | Faults | Runs                                                     | Deadline (s)                                                        | Mean cov. at deadline                                                      | Min cov. at deadline                                                      | Runs with cov. >= 0.95 (%)                                               |
+========+========+==========================================================+=====================================================================+============================================================================+===========================================================================+==========================================================================+
| small  | none   | <!--num:count(| map_size=small, failure_level=none)-->5  | <!--num:max(deadline_s| map_size=small, failure_level=none)-->240   | <!--num:mean(cov_at_deadline| map_size=small, failure_level=none)-->0.999  | <!--num:min(cov_at_deadline| map_size=small, failure_level=none)-->0.995  | <!--num:pct(coverage_ok==1| map_size=small, failure_level=none)-->100.0  |
+--------+--------+----------------------------------------------------------+---------------------------------------------------------------------+----------------------------------------------------------------------------+---------------------------------------------------------------------------+--------------------------------------------------------------------------+
| small  | low    | <!--num:count(| map_size=small, failure_level=low)-->5   | <!--num:max(deadline_s| map_size=small, failure_level=low)-->360    | <!--num:mean(cov_at_deadline| map_size=small, failure_level=low)-->1.000   | <!--num:min(cov_at_deadline| map_size=small, failure_level=low)-->1.000   | <!--num:pct(coverage_ok==1| map_size=small, failure_level=low)-->100.0   |
+--------+--------+----------------------------------------------------------+---------------------------------------------------------------------+----------------------------------------------------------------------------+---------------------------------------------------------------------------+--------------------------------------------------------------------------+
| small  | high   | <!--num:count(| map_size=small, failure_level=high)-->5  | <!--num:max(deadline_s| map_size=small, failure_level=high)-->360   | <!--num:mean(cov_at_deadline| map_size=small, failure_level=high)-->1.000  | <!--num:min(cov_at_deadline| map_size=small, failure_level=high)-->1.000  | <!--num:pct(coverage_ok==1| map_size=small, failure_level=high)-->100.0  |
+--------+--------+----------------------------------------------------------+---------------------------------------------------------------------+----------------------------------------------------------------------------+---------------------------------------------------------------------------+--------------------------------------------------------------------------+
| medium | none   | <!--num:count(| map_size=medium, failure_level=none)-->5 | <!--num:max(deadline_s| map_size=medium, failure_level=none)-->710  | <!--num:mean(cov_at_deadline| map_size=medium, failure_level=none)-->0.989 | <!--num:min(cov_at_deadline| map_size=medium, failure_level=none)-->0.982 | <!--num:pct(coverage_ok==1| map_size=medium, failure_level=none)-->100.0 |
+--------+--------+----------------------------------------------------------+---------------------------------------------------------------------+----------------------------------------------------------------------------+---------------------------------------------------------------------------+--------------------------------------------------------------------------+
| medium | low    | <!--num:count(| map_size=medium, failure_level=low)-->5  | <!--num:max(deadline_s| map_size=medium, failure_level=low)-->1065  | <!--num:mean(cov_at_deadline| map_size=medium, failure_level=low)-->1.000  | <!--num:min(cov_at_deadline| map_size=medium, failure_level=low)-->1.000  | <!--num:pct(coverage_ok==1| map_size=medium, failure_level=low)-->100.0  |
+--------+--------+----------------------------------------------------------+---------------------------------------------------------------------+----------------------------------------------------------------------------+---------------------------------------------------------------------------+--------------------------------------------------------------------------+
| medium | high   | <!--num:count(| map_size=medium, failure_level=high)-->5 | <!--num:max(deadline_s| map_size=medium, failure_level=high)-->1065 | <!--num:mean(cov_at_deadline| map_size=medium, failure_level=high)-->1.000 | <!--num:min(cov_at_deadline| map_size=medium, failure_level=high)-->1.000 | <!--num:pct(coverage_ok==1| map_size=medium, failure_level=high)-->100.0 |
+--------+--------+----------------------------------------------------------+---------------------------------------------------------------------+----------------------------------------------------------------------------+---------------------------------------------------------------------------+--------------------------------------------------------------------------+
| large  | none   | <!--num:count(| map_size=large, failure_level=none)-->5  | <!--num:max(deadline_s| map_size=large, failure_level=none)-->2460  | <!--num:mean(cov_at_deadline| map_size=large, failure_level=none)-->0.992  | <!--num:min(cov_at_deadline| map_size=large, failure_level=none)-->0.972  | <!--num:pct(coverage_ok==1| map_size=large, failure_level=none)-->100.0  |
+--------+--------+----------------------------------------------------------+---------------------------------------------------------------------+----------------------------------------------------------------------------+---------------------------------------------------------------------------+--------------------------------------------------------------------------+
| large  | low    | <!--num:count(| map_size=large, failure_level=low)-->5   | <!--num:max(deadline_s| map_size=large, failure_level=low)-->3690   | <!--num:mean(cov_at_deadline| map_size=large, failure_level=low)-->1.000   | <!--num:min(cov_at_deadline| map_size=large, failure_level=low)-->1.000   | <!--num:pct(coverage_ok==1| map_size=large, failure_level=low)-->100.0   |
+--------+--------+----------------------------------------------------------+---------------------------------------------------------------------+----------------------------------------------------------------------------+---------------------------------------------------------------------------+--------------------------------------------------------------------------+
| large  | high   | <!--num:count(| map_size=large, failure_level=high)-->5  | <!--num:max(deadline_s| map_size=large, failure_level=high)-->3690  | <!--num:mean(cov_at_deadline| map_size=large, failure_level=high)-->1.000  | <!--num:min(cov_at_deadline| map_size=large, failure_level=high)-->1.000  | <!--num:pct(coverage_ok==1| map_size=large, failure_level=high)-->100.0  |
+--------+--------+----------------------------------------------------------+---------------------------------------------------------------------+----------------------------------------------------------------------------+---------------------------------------------------------------------------+--------------------------------------------------------------------------+

Coverage reached 95 % by the deadline in <!--num:coord2.pass_pct-->100.0 % of runs without faults (deadline
$T_{\max}$), in <!--num:fault3.pass_pct-->100.0 % of runs with low or high faults, and in
<!--num:fault2.pass_pct-->100.0 % of high-fault runs (deadline $1.5\,T_{\max}$). Every run went on to image almost
all reachable cells, though not every cell: every run met its coverage rule, and the lowest final coverage over
the <!--num:matrix.n_runs-->45 runs was <!--num:min(cov_final)-->0.9995 (large map, seed 1005, with and without
low faults). The mean coverage at the deadline is below 1
for runs without faults only because their deadline is the shorter $T_{\max}$.

Table: Mean time to 95 % coverage in seconds, by map size and failure level, with the coverage deadline
$T_{\max}$ (held-out seeds, simulation).

+--------+------------------------------------------------------------------+-----------------------------------------------------------------+------------------------------------------------------------------+---------------------------------------------+
| Map    | No faults                                                        | Low faults                                                      | High faults                                                      | $T_{\max}$                                  |
+========+==================================================================+=================================================================+==================================================================+=============================================+
| small  | <!--num:mean(t95_s| map_size=small, failure_level=none)-->179.4  | <!--num:mean(t95_s| map_size=small, failure_level=low)-->179.4  | <!--num:mean(t95_s| map_size=small, failure_level=high)-->247.0  | <!--num:max(t_max_s| map_size=small)-->240  |
+--------+------------------------------------------------------------------+-----------------------------------------------------------------+------------------------------------------------------------------+---------------------------------------------+
| medium | <!--num:mean(t95_s| map_size=medium, failure_level=none)-->625.0 | <!--num:mean(t95_s| map_size=medium, failure_level=low)-->625.0 | <!--num:mean(t95_s| map_size=medium, failure_level=high)-->771.0 | <!--num:max(t_max_s| map_size=medium)-->710 |
+--------+------------------------------------------------------------------+-----------------------------------------------------------------+------------------------------------------------------------------+---------------------------------------------+
| large  | <!--num:mean(t95_s| map_size=large, failure_level=none)-->2219.2 | <!--num:mean(t95_s| map_size=large, failure_level=low)-->2219.2 | <!--num:mean(t95_s| map_size=large, failure_level=high)-->2715.6 | <!--num:max(t_max_s| map_size=large)-->2460 |
+--------+------------------------------------------------------------------+-----------------------------------------------------------------+------------------------------------------------------------------+---------------------------------------------+

The low failure level (10 % packet loss and a 10 s blackout, no scout failure) did not change the time to 95 %
coverage: on every seed the no-fault and low-fault runs reached 95 % at the same time. This is consistent with the
scouts continuing their sweep plans through short radio gaps. The high level slows coverage, since the remaining two scouts must also sweep the failed
scout's region. The slowest high-fault run per map needed
<!--num:max(t95_s| map_size=small, failure_level=high)-->293 s (small),
<!--num:max(t95_s| map_size=medium, failure_level=high)-->866 s (medium) and
<!--num:max(t95_s| map_size=large, failure_level=high)-->2923 s (large), longer than $T_{\max}$ on every map size but
within $1.5\,T_{\max}$. The extended fault deadline is therefore what these runs needed, not slack.

<!-- Figure provenance: results/figures/08a_eval_coverage.png.json records the sha256 of its figure CSV
(results/figures/csv/08a_eval_coverage.csv) and of its 46 inputs (results/matrix.csv and the 45 runs/matrix/*/trace.csv).
All matched the files on disk on 2026-12-06, and the recorded matrix.csv hash equals the one report-check uses.
make report-check now re-verifies these hashes on every run. -->
![Coverage of reachable cells over time by map size and failure level (held-out seeds, simulation). Line: median over the five seeds; band: minimum to maximum. Dashed lines: $T_{\max}$ and $1.5\,T_{\max}$. The no-fault median line is hidden under the low-fault line; on every seed both levels reach 95 % coverage at the same time.](../../results/figures/08a_eval_coverage.png){width=100%}

### 6.4 Victims

Table: Victim detection by failure level and by map size (sums and means over runs, simulation).

+--------------+------------------------------------------------------+---------------------------------------------------------+------------------------------------------------------+--------------------------------------------------------+-----------------------------------------------------------+----------------------------------------------------------------+
| Group        | True victims                                         | Reported                                                | Matched                                              | Mean recall                                            | Mean precision                                            | Median geotag error (m)                                        |
+==============+======================================================+=========================================================+======================================================+========================================================+===========================================================+================================================================+
| faults: none | <!--num:sum(victim_n_true| failure_level=none)-->300 | <!--num:sum(victim_n_reported| failure_level=none)-->70 | <!--num:sum(victim_matched| failure_level=none)-->52 | <!--num:mean(victim_recall| failure_level=none)-->0.17 | <!--num:mean(victim_precision| failure_level=none)-->0.71 | <!--num:median(geotag_err_median_m| failure_level=none)-->2.85 |
+--------------+------------------------------------------------------+---------------------------------------------------------+------------------------------------------------------+--------------------------------------------------------+-----------------------------------------------------------+----------------------------------------------------------------+
| faults: low  | <!--num:sum(victim_n_true| failure_level=low)-->300  | <!--num:sum(victim_n_reported| failure_level=low)-->71  | <!--num:sum(victim_matched| failure_level=low)-->53  | <!--num:mean(victim_recall| failure_level=low)-->0.18  | <!--num:mean(victim_precision| failure_level=low)-->0.71  | <!--num:median(geotag_err_median_m| failure_level=low)-->2.85  |
+--------------+------------------------------------------------------+---------------------------------------------------------+------------------------------------------------------+--------------------------------------------------------+-----------------------------------------------------------+----------------------------------------------------------------+
| faults: high | <!--num:sum(victim_n_true| failure_level=high)-->300 | <!--num:sum(victim_n_reported| failure_level=high)-->61 | <!--num:sum(victim_matched| failure_level=high)-->49 | <!--num:mean(victim_recall| failure_level=high)-->0.16 | <!--num:mean(victim_precision| failure_level=high)-->0.68 | <!--num:median(geotag_err_median_m| failure_level=high)-->2.67 |
+--------------+------------------------------------------------------+---------------------------------------------------------+------------------------------------------------------+--------------------------------------------------------+-----------------------------------------------------------+----------------------------------------------------------------+
| map: small   | <!--num:sum(victim_n_true| map_size=small)-->300     | <!--num:sum(victim_n_reported| map_size=small)-->67     | <!--num:sum(victim_matched| map_size=small)-->59     | <!--num:mean(victim_recall| map_size=small)-->0.20     | <!--num:mean(victim_precision| map_size=small)-->0.89     | <!--num:median(geotag_err_median_m| map_size=small)-->2.53     |
+--------------+------------------------------------------------------+---------------------------------------------------------+------------------------------------------------------+--------------------------------------------------------+-----------------------------------------------------------+----------------------------------------------------------------+
| map: medium  | <!--num:sum(victim_n_true| map_size=medium)-->300    | <!--num:sum(victim_n_reported| map_size=medium)-->88    | <!--num:sum(victim_matched| map_size=medium)-->65    | <!--num:mean(victim_recall| map_size=medium)-->0.22    | <!--num:mean(victim_precision| map_size=medium)-->0.71    | <!--num:median(geotag_err_median_m| map_size=medium)-->3.07    |
+--------------+------------------------------------------------------+---------------------------------------------------------+------------------------------------------------------+--------------------------------------------------------+-----------------------------------------------------------+----------------------------------------------------------------+
| map: large   | <!--num:sum(victim_n_true| map_size=large)-->300     | <!--num:sum(victim_n_reported| map_size=large)-->47     | <!--num:sum(victim_matched| map_size=large)-->30     | <!--num:mean(victim_recall| map_size=large)-->0.10     | <!--num:mean(victim_precision| map_size=large)-->0.51     | <!--num:median(geotag_err_median_m| map_size=large)-->2.85     |
+--------------+------------------------------------------------------+---------------------------------------------------------+------------------------------------------------------+--------------------------------------------------------+-----------------------------------------------------------+----------------------------------------------------------------+

Without faults, pooled recall was <!--num:coord1.recall_pooled-->0.17 and the pooled false-victim rate was
<!--num:coord1.false_victim_rate_pooled-->0.26. Pooled values sum over runs: recall is matched victims
(<!--num:sum(victim_matched| failure_level=none)-->52) over true victims
(<!--num:sum(victim_n_true| failure_level=none)-->300), and the false-victim rate is one minus matched over reported
victims (<!--num:sum(victim_n_reported| failure_level=none)-->70), so pooled precision is one minus the
false-victim rate. The swarm therefore reports few victims, but most of its reports are real people: it operates at moderate precision and low recall. Recall is lowest on the large map, where
<!--num:count_if(victim_matched==0| map_size=large)-->7 of the <!--num:count(| map_size=large)-->15 runs matched no
victim at all. The median geotag error of matched reports stays well inside the 5 m match radius on every map
size. A run without any report counts as precision 1
(<!--num:count_if(victim_n_reported==0)-->2 runs, both on the large map), which raises the large-map mean
precision. The low failure level (10 % packet loss, 10 s blackout) changed the time to 95 % coverage on no seed and the
victim results on only three seed pairs, by one report each: small map, seed 1002 (matched
<!--num:sum(victim_matched | run_id=small_none_s1002)-->3 without faults against
<!--num:sum(victim_matched | run_id=small_low_s1002)-->4 with low faults; reported
<!--num:sum(victim_n_reported | run_id=small_none_s1002)-->4 against
<!--num:sum(victim_n_reported | run_id=small_low_s1002)-->5), large map, seed 1002 (reported
<!--num:sum(victim_n_reported | run_id=large_none_s1002)-->2 against
<!--num:sum(victim_n_reported | run_id=large_low_s1002)-->1) and large map, seed 1004 (reported
<!--num:sum(victim_n_reported | run_id=large_none_s1004)-->7 against
<!--num:sum(victim_n_reported | run_id=large_low_s1004)-->8). On every other seed both levels matched and reported
the same number of victims. The high level, which removes one of three cameras partway through the mission,
lowers mean recall only slightly (table above).

<!-- Figure provenance: results/figures/08b_eval_victims.png.json records the sha256 of its figure CSV
(results/figures/csv/08b_eval_victims.csv) and of its input results/matrix.csv. Both matched the files on disk on
2026-12-06, and the recorded matrix.csv hash equals the one report-check uses. make report-check now re-verifies these hashes on every run. -->
![Victim recall (left) and precision (right) by map size and failure level (held-out seeds, simulation). Bars: mean over the five seeds; dots: individual runs. Matching is one-to-one within 5 m.](../../results/figures/08b_eval_victims.png){width=100%}

**Why recall is low (our interpretation, not tested by an ablation).** The detector itself is not the main
loss: on real HERIDAL test photos it finds a fraction <!--num:mean(recall | split=test)@detector-->0.757 of the
people (Section 6.2). The loss happens later, in the simulated mission pipeline:

- *Rendering and scale.* From 40 m a person is a few dozen pixels long (about 3.8 cm/px, Section 4.1). Even in
  the tuning comparison of Section 6.1, the chosen detector mode found only a fraction
  <!--num:max(frame_recall| det_mode=tiled, sprite_mode=camera)@modes-->0.537 of the victims in view per frame.
- *Confidence model.* The fitted look-confidence model (Section 4.2) was learned on tuning looks of which only a
  minority were people (`swarm/experiments/fitted/confidence_model.json`), which pulls its outputs down. A track
  is reported only when its fused probability reaches 0.5 (Section 4.3), so a victim seen in only one or two weak
  looks can stay below the reporting threshold.
- *Confirmation rules and mission length.* The confirmation rules (Section 4.5: only tracks with confidence of
  at least 0.35 get a confirmation visit, and new visits are issued for at most 240 s after coverage is complete)
  were not re-tuned for the trained detector. On the small map, held-out missions without faults
  ended by <!--num:max(t_end_s| map_size=small, failure_level=none)-->451.7 s, earlier than the small-map tuning
  missions on which the confidence model was fitted, so there was less time for confirmation visits.

All of these settings were frozen with the evaluation configuration (2026-12-06) before any held-out run, and
nothing was changed after seeing the held-out results. We report the resulting precision–recall trade-off as it
is; we did not measure how the numbers would change with other settings.

### 6.5 STL specifications

Table: Robustness by specification over the applicable runs. "Vacuous" counts runs where the specification's
trigger never happened.

+------------------+------------------------+----------------------------------------------+-------------------------------------------------------------------+------------------------------------------------------------------------------+-----------------------------------------------------------------+
| Specification    | Runs used              | Runs                                         | rho > 0 (%)                                                       | Vacuous runs                                                                 | Min rho                                                         |
+==================+========================+==============================================+===================================================================+==============================================================================+=================================================================+
| separation       | all runs               | <!--num:count(|)-->45                        | <!--num:pct(rho_separation>0)-->100.0                             | <!--num:count_if(status_separation==vacuous)-->0                             | <!--num:min(rho_separation)-->2.986                             |
+------------------+------------------------+----------------------------------------------+-------------------------------------------------------------------+------------------------------------------------------------------------------+-----------------------------------------------------------------+
| nfz              | all runs               | <!--num:count(|)-->45                        | <!--num:pct(rho_nfz>0)-->100.0                                    | <!--num:count_if(status_nfz==vacuous)-->0                                    | <!--num:min(rho_nfz)-->11.793                                   |
+------------------+------------------------+----------------------------------------------+-------------------------------------------------------------------+------------------------------------------------------------------------------+-----------------------------------------------------------------+
| coverage_tmax    | failure_level=none     | <!--num:count(| failure_level=none)-->15     | <!--num:pct(rho_coverage_tmax>0| failure_level=none)-->100.0      | <!--num:count_if(status_coverage_tmax==vacuous| failure_level=none)-->0      | <!--num:min(rho_coverage_tmax| failure_level=none)-->0.022      |
+------------------+------------------------+----------------------------------------------+-------------------------------------------------------------------+------------------------------------------------------------------------------+-----------------------------------------------------------------+
| coverage_fault   | failure_level=low/high | <!--num:count(| failure_level=low/high)-->30 | <!--num:pct(rho_coverage_fault>0| failure_level=low/high)-->100.0 | <!--num:count_if(status_coverage_fault==vacuous| failure_level=low/high)-->0 | <!--num:min(rho_coverage_fault| failure_level=low/high)-->0.050 |
+------------------+------------------------+----------------------------------------------+-------------------------------------------------------------------+------------------------------------------------------------------------------+-----------------------------------------------------------------+
| reassign         | failure_level=high     | <!--num:count(| failure_level=high)-->15     | <!--num:pct(rho_reassign>0| failure_level=high)-->100.0           | <!--num:count_if(status_reassign==vacuous| failure_level=high)-->0           | <!--num:min(rho_reassign| failure_level=high)-->10.000          |
+------------------+------------------------+----------------------------------------------+-------------------------------------------------------------------+------------------------------------------------------------------------------+-----------------------------------------------------------------+
| reassign_event   | failure_level=high     | <!--num:count(| failure_level=high)-->15     | <!--num:pct(rho_reassign_event>0| failure_level=high)-->100.0     | <!--num:count_if(status_reassign_event==vacuous| failure_level=high)-->0     | <!--num:min(rho_reassign_event| failure_level=high)-->0.500     |
+------------------+------------------------+----------------------------------------------+-------------------------------------------------------------------+------------------------------------------------------------------------------+-----------------------------------------------------------------+
| detection        | failure_level=high     | <!--num:count(| failure_level=high)-->15     | <!--num:pct(rho_detection>0| failure_level=high)-->86.7           | <!--num:count_if(status_detection==vacuous| failure_level=high)-->0          | <!--num:min(rho_detection| failure_level=high)-->-24.890        |
+------------------+------------------------+----------------------------------------------+-------------------------------------------------------------------+------------------------------------------------------------------------------+-----------------------------------------------------------------+
| comms_recovery   | failure_level=low/high | <!--num:count(| failure_level=low/high)-->30 | <!--num:pct(rho_comms_recovery>0| failure_level=low/high)-->100.0 | <!--num:count_if(status_comms_recovery==vacuous| failure_level=low/high)-->0 | <!--num:min(rho_comms_recovery| failure_level=low/high)-->0.863 |
+------------------+------------------------+----------------------------------------------+-------------------------------------------------------------------+------------------------------------------------------------------------------+-----------------------------------------------------------------+
| no_false_failure | all runs               | <!--num:count(|)-->45                        | <!--num:pct(rho_no_false_failure>0)-->100.0                       | <!--num:count_if(status_no_false_failure==vacuous)-->30                      | <!--num:min(rho_no_false_failure)-->0.500                       |
+------------------+------------------------+----------------------------------------------+-------------------------------------------------------------------+------------------------------------------------------------------------------+-----------------------------------------------------------------+

Separation held with positive robustness in <!--num:form2.separation_pass_pct-->100.0 % of runs, with a minimum
of <!--num:form2.min_rho_separation_m-->2.99 m. NFZ compliance held in <!--num:form2.nfz_pass_pct-->100.0 % of
runs, with a minimum of <!--num:form2.min_rho_nfz_m-->11.79 m. Both held together in
<!--num:form2.pass_pct-->100.0 % of runs. Reassignment within 10 s held in
<!--num:fault1.reassign_pass_pct-->100.0 % of high-fault runs.

- *Separation.* The minimum separation robustness is slightly below the 3 m that the barrier guarantee gives
  under assumptions A1–A4 (Section 4.7), so the closest pair came marginally inside $r_{\text{safe}}$ but stayed
  far from $d_{\min}$.
- *Reassignment.* The minimum reassign robustness over the high-fault runs equals the full 10 s bound, so no work
  was ever left orphaned: the failed scout's cells were replanned in the same coordinator tick in which the failure
  was declared.
- *Communication recovery and false failures.* After every blackout, every live scout was heard again and stayed
  fresh within the required time, and no live scout was ever declared failed. no_false_failure is vacuous in the
  <!--num:count_if(status_no_false_failure==vacuous)-->30 runs without a scout failure, because nobody was declared
  there; it is checked non-vacuously only in the high-fault runs.
- *Coverage by $T_{\max}$* is checked only on runs without faults. On fault runs the matrix records it as not
  applicable; those runs are judged by coverage_fault, with the $1.5\,T_{\max}$ deadline.
- *Detection.* The detection bound $B$ was violated in
  <!--num:count_if(rho_detection<0 | failure_level=high)-->2 of the
  <!--num:count(| failure_level=high)-->15 high-fault runs: small map, seed 1004 (robustness
  <!--num:min(rho_detection | run_id=small_high_s1004)-->-24.89 s) and medium map, seed 1004 (robustness
  <!--num:min(rho_detection | run_id=medium_high_s1004)-->-14.79 s). In both runs the scout was killed while the
  30 s blackout was in progress, and the coordinator declared it failed about one heartbeat timeout after the link
  returned, then reassigned its work in the same tick (`runs/matrix/<run>/meta.json`, field `fault_schedule`, and
  `events.jsonl`). These are exactly the high-fault runs whose failure time fell inside the blackout; in every
  other high-fault run the failure was declared within $B$. This is the mechanism that falsification found for every detection counterexample (Section 6.6):
  a failure is not observable during a blackout, so no heartbeat detector can declare it within $B$ of the failure
  itself. The specification's clock should start when the failure becomes observable, that is, at the later of
  the failure and the end of the blackout; we keep it as written and report the violations.

![Robustness per run and specification by failure level (held-out seeds, simulation). Filled markers are checked runs, hollow markers vacuous runs, crosses runs where the specification does not apply.](../../results/plots/robustness_distributions.png){width=100%}

### 6.6 Falsification

Table: Falsification campaigns per specification and method, final code after the fixes described below (small
map, tuning seeds, no perception, simulation).

+------------------+---------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------+
| Specification    | TPE: falsified / campaigns                                                                                                                        | TPE: min best rho                                                                   | Random: falsified / campaigns                                                                                                                           | Random: min best rho                                                                   |
+==================+===================================================================================================================================================+=====================================================================================+=========================================================================================================================================================+========================================================================================+
| separation       | <!--num:max(n_falsified| spec=separation, method=tpe)@falsify-->0 / <!--num:max(n_campaigns| spec=separation, method=tpe)@falsify-->3             | <!--num:min(min_best_robustness| spec=separation, method=tpe)@falsify-->0.928       | <!--num:max(n_falsified| spec=separation, method=random)@falsify-->0 / <!--num:max(n_campaigns| spec=separation, method=random)@falsify-->3             | <!--num:min(min_best_robustness| spec=separation, method=random)@falsify-->2.848       |
+------------------+---------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------+
| nfz              | <!--num:max(n_falsified| spec=nfz, method=tpe)@falsify-->3 / <!--num:max(n_campaigns| spec=nfz, method=tpe)@falsify-->3                           | <!--num:min(min_best_robustness| spec=nfz, method=tpe)@falsify-->-10.496            | <!--num:max(n_falsified| spec=nfz, method=random)@falsify-->3 / <!--num:max(n_campaigns| spec=nfz, method=random)@falsify-->3                           | <!--num:min(min_best_robustness| spec=nfz, method=random)@falsify-->-10.405            |
+------------------+---------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------+
| coverage_fault   | <!--num:max(n_falsified| spec=coverage_fault, method=tpe)@falsify-->0 / <!--num:max(n_campaigns| spec=coverage_fault, method=tpe)@falsify-->3     | <!--num:min(min_best_robustness| spec=coverage_fault, method=tpe)@falsify-->0.039   | <!--num:max(n_falsified| spec=coverage_fault, method=random)@falsify-->0 / <!--num:max(n_campaigns| spec=coverage_fault, method=random)@falsify-->3     | <!--num:min(min_best_robustness| spec=coverage_fault, method=random)@falsify-->0.045   |
+------------------+---------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------+
| reassign         | <!--num:max(n_falsified| spec=reassign, method=tpe)@falsify-->0 / <!--num:max(n_campaigns| spec=reassign, method=tpe)@falsify-->3                 | <!--num:min(min_best_robustness| spec=reassign, method=tpe)@falsify-->10.000        | <!--num:max(n_falsified| spec=reassign, method=random)@falsify-->0 / <!--num:max(n_campaigns| spec=reassign, method=random)@falsify-->3                 | <!--num:min(min_best_robustness| spec=reassign, method=random)@falsify-->10.000        |
+------------------+---------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------+
| detection        | <!--num:max(n_falsified| spec=detection, method=tpe)@falsify-->2 / <!--num:max(n_campaigns| spec=detection, method=tpe)@falsify-->3               | <!--num:min(min_best_robustness| spec=detection, method=tpe)@falsify-->-29.400      | <!--num:max(n_falsified| spec=detection, method=random)@falsify-->3 / <!--num:max(n_campaigns| spec=detection, method=random)@falsify-->3               | <!--num:min(min_best_robustness| spec=detection, method=random)@falsify-->-25.301      |
+------------------+---------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------+
| comms_recovery   | <!--num:max(n_falsified| spec=comms_recovery, method=tpe)@falsify-->0 / <!--num:max(n_campaigns| spec=comms_recovery, method=tpe)@falsify-->3     | <!--num:min(min_best_robustness| spec=comms_recovery, method=tpe)@falsify-->0.570   | <!--num:max(n_falsified| spec=comms_recovery, method=random)@falsify-->0 / <!--num:max(n_campaigns| spec=comms_recovery, method=random)@falsify-->3     | <!--num:min(min_best_robustness| spec=comms_recovery, method=random)@falsify-->0.810   |
+------------------+---------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------+
| no_false_failure | <!--num:max(n_falsified| spec=no_false_failure, method=tpe)@falsify-->0 / <!--num:max(n_campaigns| spec=no_false_failure, method=tpe)@falsify-->3 | <!--num:min(min_best_robustness| spec=no_false_failure, method=tpe)@falsify-->0.500 | <!--num:max(n_falsified| spec=no_false_failure, method=random)@falsify-->0 / <!--num:max(n_campaigns| spec=no_false_failure, method=random)@falsify-->3 | <!--num:min(min_best_robustness| spec=no_false_failure, method=random)@falsify-->0.500 |
+------------------+---------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------+

Over all specifications, TPE falsified <!--num:sum(n_falsified | method=tpe)@falsify-->5 of
<!--num:sum(n_campaigns | method=tpe)@falsify-->21 campaigns, and random search
<!--num:sum(n_falsified | method=random)@falsify-->6 of <!--num:sum(n_campaigns | method=random)@falsify-->21.

**Root causes of the remaining counterexamples.** Each distinct counterexample of the final campaign was
re-simulated and re-monitored; <!--num:pct(identical_all_specs==True)@falsify_cex-->100.0 % reproduced the
robustness of every specification bit for bit. Each was then classified by a fixed rule
(`swarm/formal/falsify_report.py`):

- *nfz: a failed scout, not the controller.* All
  <!--num:count_if(class==nfz_failed_drifting_scout | spec=nfz)@falsify_cex-->705 of the
  <!--num:count(| spec=nfz)@falsify_cex-->705 distinct NFZ counterexamples fall in the class "failed drifting
  scout": the drone inside the NFZ is the failed scout, with silent drift on. In the simulator, a drifting scout
  ignores velocity commands but still follows its last waypoint, the hover point above its launch pad, so it flies
  home in a straight line and crosses whatever NFZ lies in between. No controller commands a failed drone, so we
  classify this as a fault-model issue and keep the specification, which covers every airborne drone. It is also
  a simulator modelling choice: a real failed drone might instead drift with the wind. With silent drift removed
  from the search space (every airborne drone is then commanded by the controller), neither method falsified the
  NFZ specification: <!--num:sum(n_falsified | spec=nfz)@falsify_nodrift-->0 of
  <!--num:sum(n_campaigns | spec=nfz)@falsify_nodrift-->6 campaigns, with the lowest robustness found
  <!--num:min(min_best_robustness | spec=nfz)@falsify_nodrift-->10.6 m. The system-level remedy is an onboard
  geofence or failsafe on each scout, which no coordinator change can provide.
- *detection: an observability limit of the specification.* All
  <!--num:count_if(class==detect_masked_by_blackout | spec=detection)@falsify_cex-->490 of the
  <!--num:count(| spec=detection)@falsify_cex-->490 distinct detection counterexamples are failures hidden by a
  blackout: the blackout overlaps the interval from the failure to the detection bound $B$. As Section 4.6
  explains, no heartbeat detector can see such a failure before the link returns.

**Before and after the safety fixes.** The final campaign above was the second run of the same falsification.
The first run used the same command, budget, number of campaigns, optimiser seeds and scenario seeds, on the code
before two fixes. It found two defects that the final run no longer finds.

Table: The two specifications whose verdict changed between the first falsification run (before the fixes) and
the final run (after), per method (small map, tuning seeds, no perception, simulation).

+------------------+--------+-----------------------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+--------------------------------------------------------------------------------------+
| Specification    | Method | Before: falsified / campaigns                                                                                                                                         | Before: min best rho                                                                         | After: falsified / campaigns                                                                                                                            | After: min best rho                                                                  |
+==================+========+=======================================================================================================================================================================+==============================================================================================+=========================================================================================================================================================+======================================================================================+
| separation       | TPE    | <!--num:max(n_falsified| spec=separation, method=tpe)@falsify_prefix-->1 / <!--num:max(n_campaigns| spec=separation, method=tpe)@falsify_prefix-->3                   | <!--num:min(min_best_robustness| spec=separation, method=tpe)@falsify_prefix-->-1.317        | <!--num:max(n_falsified| spec=separation, method=tpe)@falsify-->0 / <!--num:max(n_campaigns| spec=separation, method=tpe)@falsify-->3                   | <!--num:min(min_best_robustness| spec=separation, method=tpe)@falsify-->0.928        |
+------------------+--------+-----------------------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+--------------------------------------------------------------------------------------+
| separation       | random | <!--num:max(n_falsified| spec=separation, method=random)@falsify_prefix-->0 / <!--num:max(n_campaigns| spec=separation, method=random)@falsify_prefix-->3             | <!--num:min(min_best_robustness| spec=separation, method=random)@falsify_prefix-->0.150      | <!--num:max(n_falsified| spec=separation, method=random)@falsify-->0 / <!--num:max(n_campaigns| spec=separation, method=random)@falsify-->3             | <!--num:min(min_best_robustness| spec=separation, method=random)@falsify-->2.848     |
+------------------+--------+-----------------------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+--------------------------------------------------------------------------------------+
| no_false_failure | TPE    | <!--num:max(n_falsified| spec=no_false_failure, method=tpe)@falsify_prefix-->0 / <!--num:max(n_campaigns| spec=no_false_failure, method=tpe)@falsify_prefix-->3       | <!--num:min(min_best_robustness| spec=no_false_failure, method=tpe)@falsify_prefix-->0.5     | <!--num:max(n_falsified| spec=no_false_failure, method=tpe)@falsify-->0 / <!--num:max(n_campaigns| spec=no_false_failure, method=tpe)@falsify-->3       | <!--num:min(min_best_robustness| spec=no_false_failure, method=tpe)@falsify-->0.5    |
+------------------+--------+-----------------------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+--------------------------------------------------------------------------------------+
| no_false_failure | random | <!--num:max(n_falsified| spec=no_false_failure, method=random)@falsify_prefix-->1 / <!--num:max(n_campaigns| spec=no_false_failure, method=random)@falsify_prefix-->3 | <!--num:min(min_best_robustness| spec=no_false_failure, method=random)@falsify_prefix-->-0.5 | <!--num:max(n_falsified| spec=no_false_failure, method=random)@falsify-->0 / <!--num:max(n_campaigns| spec=no_false_failure, method=random)@falsify-->3 | <!--num:min(min_best_robustness| spec=no_false_failure, method=random)@falsify-->0.5 |
+------------------+--------+-----------------------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+--------------------------------------------------------------------------------------+

Separation robustness is in metres; no_false_failure robustness is a Boolean margin ($+0.5$ satisfied, $-0.5$
violated). Every other specification had the same verdict in both runs.

1. *Separation (controller defect).* In the first run, a live scout came closer than $d_{\min}$ to a failed
   scout that was flying home uncontrolled at about full speed. The live scout's velocity barrier (Section 4.7)
   was active, but it approved commands that the airframe, with its velocity lag and acceleration limit, could
   not reach in time, and when the QP became infeasible it braked to a stop in the intruder's path. The barrier's
   single-integrator assumption was broken. *Fix:* the braking-distance barrier of Wang, Ames and Egerstedt [30],
   mapped through the airframe's lag model, with an evasive sideways fallback (Section 4.7). An intermediate
   version whose fallback accelerated straight away from the intruder was still falsified by TPE: the failed
   scout turned back toward the live one, and fleeing along the intruder's own path cannot outrun a faster
   drone. In the final run neither method falsified separation.
2. *No false failure (controller defect).* In the first run, a live scout was declared failed after a blackout
   *shorter* than the 3 s heartbeat timeout. Such a blackout never started the outage state, so no grace period
   followed it. When the link returned, the first scout heard made "another scout was heard within 1 s" true,
   and a live scout whose first messages after the blackout were lost passed the timeout and was declared
   failed. It rejoined at its next message, but the declaration caused two global replans. *Fix:* the grace
   period now follows any quiet gap in which no live scout was heard for more than 1 s (Section 4.6). In the
   final run neither method falsified no_false_failure.

TPE adapts to the robustness it observes, so the two runs did not evaluate the same parameter sets. That no
counterexample was found after the fixes is evidence, not proof (Section 4.10).

<!-- TODO(results, S3): add the best-robustness-versus-simulations figure and one replay plot per root cause once
they are written with a provenance sidecar (results/falsification_figures/*.png have none, so stats_check would
fail them). -->
<!-- TODO(S8): one or two demo stills (failure, reassignment) as static figures. -->

### 6.7 Coordination ablation: no-reassignment baseline (sensor model)

**Not comparable with Sections 6.3–6.5.** This experiment uses the fitted stand-in sensor model
(`swarm/experiments/fitted/sensor_model.json`, no camera frames) instead of the ONNX detector, for every variant,
and stops every run at the same horizon. It measures one thing: what the failure-triggered reassignment
contributes. Its numbers are not estimates of the full system's performance (simulation).

**Setup.** The controllers differ only in two switches in `swarm/coordination/params.py`. Partition, sweeps, tag
fusion, confirmation visits and the CBF filter are identical.

- *Dynamic*: the evaluated controller. A heartbeat-declared failure triggers the global replan (Section 4.6), and
  idle scouts can rebalance the remaining cells.
- *B0, no reassignment*: the initial partition is never changed. The failed scout keeps its search task, so its
  cells stay orphaned. This is the baseline that Section 6.1 names.
- *B1, no failure replan* (optional extension): idle rebalancing is kept, so orphaned cells are picked up only when
  a surviving scout runs out of work.

Each variant ran the held-out seeds 1001–1005 on the three maps at the *high* failure level (one scout killed,
30 % loss, 30 s blackout), <!--num:max(n_runs | failure_level=high, map_size=all, variant=dynamic)@ablation_sum-->15
runs per variant. The killed scout, kill time and blackout come from a per-seed random stream that the controller
does not use. The script checks that they are identical across variants, so each seed gives a paired comparison.
They are also the same draws as in the high-fault runs of the main matrix. One seed draws the same killed scout
and the same kill and blackout times, as fractions of $T_{\max}$, on all three maps (`swarm/sim/faults.py`). The
<!--num:max(n_pairs | failure_level=high, map_size=all, variant=b0)@ablation_sum-->15 pairs therefore form only
<!--num:max(n_seeds | failure_level=high, map_size=all, variant=b0)@ablation_sum-->5 independent fault draws, and we
treat the seed as the unit of analysis. The kill times fall between <!--num:max(kill_frac_min | failure_level=high, map_size=all, variant=dynamic)@ablation_sum-->0.36
and <!--num:max(kill_frac_max | failure_level=high, map_size=all, variant=dynamic)@ablation_sum-->0.60 $T_{\max}$.
Every run stops at $1.5\,T_{\max}$, the fault deadline. Coverage is read at that deadline, and the victim list is
scored at that same time for every variant. The main matrix instead scores victims at the end of the mission, which
B0 never reaches. B0 also switches off rebalancing. As a control, dynamic and B0 therefore also ran the *none*
level (<!--num:max(n_runs | failure_level=none, map_size=all, variant=b0)@ablation_sum-->15 runs each). The
$T_{\max}$ values and the frozen configuration are those of Section 6.1. The switches were first checked on the
tuning seeds 0–4, and nothing was tuned on them. `python -m swarm.experiments.ablation --split held_out --out
results/ablation` reproduces every number below.

Table: Coordination ablation, high failure level, held-out seeds, fitted sensor model (simulation). Coverage at
$1.5\,T_{\max}$; $\Delta$ = B0 minus dynamic on the same seed.

| Map | Dynamic: mean cov. | B0: mean cov. | B0: min cov. | B0: runs ≥ 0.95 (%) | Mean $\Delta$ cov. | Dynamic: mean recall | B0: mean recall |
|---|---|---|---|---|---|---|---|
| small | <!--num:max(cov_dl_mean | failure_level=high, map_size=small, variant=dynamic)@ablation_sum-->1.000 | <!--num:max(cov_dl_mean | failure_level=high, map_size=small, variant=b0)@ablation_sum-->0.960 | <!--num:max(cov_dl_min | failure_level=high, map_size=small, variant=b0)@ablation_sum-->0.896 | <!--num:max(pct_cov_ok | failure_level=high, map_size=small, variant=b0)@ablation_sum-->60.0 | <!--num:max(d_cov_mean | failure_level=high, map_size=small, variant=b0)@ablation_sum-->-0.040 | <!--num:max(recall_mean | failure_level=high, map_size=small, variant=dynamic)@ablation_sum-->0.40 | <!--num:max(recall_mean | failure_level=high, map_size=small, variant=b0)@ablation_sum-->0.34 |
| medium | <!--num:max(cov_dl_mean | failure_level=high, map_size=medium, variant=dynamic)@ablation_sum-->1.000 | <!--num:max(cov_dl_mean | failure_level=high, map_size=medium, variant=b0)@ablation_sum-->0.910 | <!--num:max(cov_dl_min | failure_level=high, map_size=medium, variant=b0)@ablation_sum-->0.835 | <!--num:max(pct_cov_ok | failure_level=high, map_size=medium, variant=b0)@ablation_sum-->20.0 | <!--num:max(d_cov_mean | failure_level=high, map_size=medium, variant=b0)@ablation_sum-->-0.090 | <!--num:max(recall_mean | failure_level=high, map_size=medium, variant=dynamic)@ablation_sum-->0.39 | <!--num:max(recall_mean | failure_level=high, map_size=medium, variant=b0)@ablation_sum-->0.30 |
| large | <!--num:max(cov_dl_mean | failure_level=high, map_size=large, variant=dynamic)@ablation_sum-->1.000 | <!--num:max(cov_dl_mean | failure_level=high, map_size=large, variant=b0)@ablation_sum-->0.866 | <!--num:max(cov_dl_min | failure_level=high, map_size=large, variant=b0)@ablation_sum-->0.784 | <!--num:max(pct_cov_ok | failure_level=high, map_size=large, variant=b0)@ablation_sum-->0.0 | <!--num:max(d_cov_mean | failure_level=high, map_size=large, variant=b0)@ablation_sum-->-0.134 | <!--num:max(recall_mean | failure_level=high, map_size=large, variant=dynamic)@ablation_sum-->0.36 | <!--num:max(recall_mean | failure_level=high, map_size=large, variant=b0)@ablation_sum-->0.29 |
| all | <!--num:max(cov_dl_mean | failure_level=high, map_size=all, variant=dynamic)@ablation_sum-->1.000 | <!--num:max(cov_dl_mean | failure_level=high, map_size=all, variant=b0)@ablation_sum-->0.912 | <!--num:max(cov_dl_min | failure_level=high, map_size=all, variant=b0)@ablation_sum-->0.784 | <!--num:max(pct_cov_ok | failure_level=high, map_size=all, variant=b0)@ablation_sum-->26.7 | <!--num:max(d_cov_mean | failure_level=high, map_size=all, variant=b0)@ablation_sum-->-0.088 | <!--num:max(recall_mean | failure_level=high, map_size=all, variant=dynamic)@ablation_sum-->0.38 | <!--num:max(recall_mean | failure_level=high, map_size=all, variant=b0)@ablation_sum-->0.31 |

![Coordination ablation: mean coverage over time with min–max band, high failure level, held-out seeds (simulation, fitted sensor model).](../../results/ablation/ablation_coverage_high.png){width=95%}

![Coverage at $1.5\,T_{\max}$ per held-out seed; lines join the same seed (same fault schedule) across variants.](../../results/ablation/ablation_paired_high.png){width=80%}

Each paragraph gives the evidence first and then our interpretation. The paired design, the metrics and the
horizon were fixed before the held-out runs. The sign tests below were chosen afterwards, so their $p$-values are
descriptive.

**Coverage.** *Evidence:* with the dynamic controller, coverage at the deadline reached at least 0.95 in
<!--num:max(pct_cov_ok | failure_level=high, map_size=all, variant=dynamic)@ablation_sum-->100.0 % of the
high-fault runs, and with B0 in <!--num:max(pct_cov_ok | failure_level=high, map_size=all, variant=b0)@ablation_sum-->26.7 %.
B0 covered less than dynamic in all
<!--num:max(n_pairs_cov_lower | failure_level=high, map_size=all, variant=b0)@ablation_sum-->15 pairs and, after
averaging over map sizes, on all <!--num:max(n_seeds_cov_lower | failure_level=high, map_size=all, variant=b0)@ablation_sum-->5
seeds. With five independent seeds, an exact two-sided sign test cannot go below
$p =$ <!--num:max(p_sign_cov_seed | failure_level=high, map_size=all, variant=b0)@ablation_sum-->0.0625, which is the
value here. Treating the 15 pairs as independent would give
<!--num:max(p_sign_cov | failure_level=high, map_size=all, variant=b0)@ablation_sum-->0.000061, which overstates the
evidence because one seed's fault draw is shared across the three maps. The mean loss grows with map size (table).
Without faults, B0 and dynamic produced identical traces on
<!--num:max(n_trace_equal_dynamic | failure_level=none, map_size=all, variant=b0)@ablation_sum-->15 of
<!--num:max(n_runs | failure_level=none, map_size=all, variant=b0)@ablation_sum-->15 runs.
*Interpretation:* the effect is consistent in direction and large: B0 is below dynamic in every pair, and in the large
map no B0 run reached 0.95. With five fault draws we cannot claim it at a conventional significance level. Because
the two controllers are identical without faults, the loss comes from the missing failure response, not from
switching off rebalancing. The growth with map size fits the explanation that the orphaned sector holds more
unsearched area on a larger map. Within one seed the kill happens at the same fraction of $T_{\max}$ on every map,
so different kill timing does not explain the trend. Together with Section 6.3, this supports the reading in
Section 6.8 that reassignment, not spare time before the deadline, is what lets two scouts finish the search.

**Victims.** *Evidence:* scored at the same time, the mean paired recall difference (B0 minus dynamic) was
<!--num:max(d_recall_mean | failure_level=high, map_size=all, variant=b0)@ablation_sum-->-0.07. B0's recall was lower
in <!--num:max(n_pairs_recall_lower | failure_level=high, map_size=all, variant=b0)@ablation_sum-->10 pairs and higher
in <!--num:max(n_pairs_recall_higher | failure_level=high, map_size=all, variant=b0)@ablation_sum-->2. Per seed, it was
lower on <!--num:max(n_seeds_recall_lower | failure_level=high, map_size=all, variant=b0)@ablation_sum-->3, higher on
<!--num:max(n_seeds_recall_higher | failure_level=high, map_size=all, variant=b0)@ablation_sum-->0 and tied on the rest
(sign test, $p =$ <!--num:max(p_sign_recall_seed | failure_level=high, map_size=all, variant=b0)@ablation_sum-->0.25).
B0 reported fewer victims (<!--num:max(n_reported_sum | failure_level=high, map_size=all, variant=b0)@ablation_sum-->191
against <!--num:max(n_reported_sum | failure_level=high, map_size=all, variant=dynamic)@ablation_sum-->252), and its mean
precision was higher (<!--num:max(precision_mean | failure_level=high, map_size=all, variant=b0)@ablation_sum-->0.59
against <!--num:max(precision_mean | failure_level=high, map_size=all, variant=dynamic)@ablation_sum-->0.54).
*Interpretation:* the victim effect is in the expected direction but inconclusive. Victims in the orphaned sector are
only part of all victims, and with the sensor model detection is itself random.

**STL.** *Evidence:* the reassignment specification (orphan age ≤ 10 s) held in
<!--num:max(pct_reassign_rho_pos | failure_level=high, map_size=all, variant=dynamic)@ablation_sum-->100.0 % of the
dynamic runs and in <!--num:max(pct_reassign_rho_pos | failure_level=high, map_size=all, variant=b0)@ablation_sum-->0.0 %
of the B0 runs, where the mean maximum orphan age was
<!--num:max(max_orphan_age_mean_s | failure_level=high, map_size=all, variant=b0)@ablation_sum-->1117.1 s. Separation and
NFZ held in <!--num:min(pct_sep_nfz_pass | failure_level=high/none, map_size=all)@ablation_sum-->100.0 % of the runs
of every variant. In the dynamic runs the failure was declared a median
<!--num:max(detect_latency_median_s | failure_level=high, map_size=all, variant=dynamic)@ablation_sum-->3.1 s after the
kill, at most <!--num:max(detect_latency_max_s | failure_level=high, map_size=all, variant=dynamic)@ablation_sum-->28.2 s,
and the replan followed the declaration within
<!--num:max(reassign_after_declare_max_s | failure_level=high, map_size=all, variant=dynamic)@ablation_sum-->0.0 s. The
two slowest detections are seed 1004 on the small and medium maps, where the kill falls inside the blackout
(Section 4.6). This is the same fault draw that produces the two detection violations of the main matrix
(Section 6.5).
*Interpretation:* B0 violates the reassignment specification by construction whenever a failure is declared more
than 10 s before the horizon, so its 0 % is a check that the monitor sees the missing mechanism, not an empirical
finding. The informative STL result is that switching reassignment off did not cost separation or NFZ margin in
these runs.

**B1.** B1 produced the same trace as B0 in
<!--num:max(n_trace_equal_b0 | failure_level=high, map_size=all, variant=b1)@ablation_sum-->15 of
<!--num:max(n_runs | failure_level=high, map_size=all, variant=b1)@ablation_sum-->15 held-out runs, so idle rebalancing
never fired before $1.5\,T_{\max}$. Our reading of the controller code is that a scout that finishes its sweep takes
confirmation visits first (`confirm_max_detour_s = 0`), so it is rarely idle while cells are still uncovered. In this
controller, the failure-triggered replan is therefore the only reassignment path that acts before the deadline.

**Formal versus empirical.** Nothing in this ablation is a formal guarantee. Each robustness value is exact for its
trace (Section 4.11), and the paired design removes fault-timing differences between variants. Every comparison
above is still simulation evidence from five fault draws under the sensor model.

**Limitations of this ablation.**

- It uses the sensor model, not the detector, and is not comparable with the ONNX matrix (Sections 6.3–6.5).
- Five independent fault draws (seeds), each reused on three maps, and one kill per run.
- B0 is a weak baseline: any reassignment should beat none. The ablation shows that the mechanism matters and how
  much; it does not show that global replanning is the best strategy.
- Packet-loss draws after the kill may differ between variants, because the message traffic differs. The fault
  schedule itself is identical.
- Runs stop at $1.5\,T_{\max}$, so how long B0 would take to finish is not measured.

### 6.8 Analysis

Each paragraph gives the evidence first and then our interpretation.

**Safety.** *Evidence:* separation and NFZ robustness were positive in every held-out run; the lowest separation
robustness was <!--num:form2.min_rho_separation_m-->2.99 m and the lowest NFZ robustness
<!--num:form2.min_rho_nfz_m-->11.79 m. The final falsification campaign also found no separation counterexample.
*Interpretation:* the braking-distance barrier kept the drones apart in every run we tried, using almost none of
its buffer. This is consistent with the guarantee of Section 4.7, but it is empirical evidence: the guarantee
does not cover several neighbours or a manoeuvring neighbour (A1). The NFZ counterexamples of falsification all
involve a failed scout flying home uncontrolled (Section 6.6), a fault mode the evaluation runs do not include.

**Faults.** *Evidence:* in the high-fault runs, reassignment always happened in the tick of the declaration,
communication always recovered after the blackout, and no live scout was declared failed. The detection bound
was violated in exactly the runs in which the scout failed during the blackout. *Interpretation:* the heartbeat
detector behaves as designed, and its one weakness is the observability limit of Section 4.6, which both the
held-out runs and falsification expose. We classify these violations as a specification (observability) issue,
not a controller defect: the bound should be measured from the moment the failure becomes observable.

**Coverage.** *Evidence:* every run reached 95 % coverage by its deadline, and the slowest high-fault runs needed
more than $T_{\max}$ but less than $1.5\,T_{\max}$. *Interpretation:* reassignment lets two scouts finish the
search after losing the third; the price is time, not coverage. $T_{\max}$ was calibrated on the same system
(Section 6.9), so this shows that the deadlines fit the system, not that they are fast in absolute terms. The
ablation of Section 6.7 tests the first part of this reading: with the same seeds and fault draws but no
reassignment, coverage at $1.5\,T_{\max}$ was lower in every pair and reached 95 % in only
<!--num:max(pct_cov_ok | failure_level=high, map_size=all, variant=b0)@ablation_sum-->26.7 % of the high-fault runs.
That result is from the sensor model, not the ONNX detector, and comes from five independent fault draws.

**Falsification.** *Evidence:* TPE falsified <!--num:sum(n_falsified | method=tpe)@falsify-->5 of
<!--num:sum(n_campaigns | method=tpe)@falsify-->21 campaigns and random search
<!--num:sum(n_falsified | method=random)@falsify-->6 of <!--num:sum(n_campaigns | method=random)@falsify-->21. On
every specification where the two differ, TPE reached the lower best robustness (Section 6.6 table), for example
<!--num:min(min_best_robustness | spec=separation, method=tpe)@falsify-->0.928 m against
<!--num:min(min_best_robustness | spec=separation, method=random)@falsify-->2.848 m for separation.
*Interpretation:* guided search pushed closer to the boundary, but it did not falsify more campaigns. With three
campaigns per specification and method this is not a statistically strong comparison, and the specifications that
neither method falsified are not proven safe (Section 4.10).

**Perception.** *Evidence:* the detector finds most people on real test photos, but pooled victim recall in the
no-fault missions is low, while most reports are correct. *Interpretation:* the system trades recall for
precision. The loss lies in the simulated mission pipeline (Section 6.4), not in the detector on real images.
Coverage explains almost none of the missed victims, since every run imaged almost all reachable cells. For a search
and rescue mission, missed victims are the costlier error, so the confirmation and reporting rules are the first
thing to revisit, on tuning seeds, in future work.

### 6.9 Limitations

- Simulation only, with flat ground and noise-free neighbour sensing.
- Five held-out seeds per cell give wide uncertainty.
- One seed draws the same killed scout and the same kill and blackout times, as fractions of $T_{\max}$, on
  all three maps, so the high-fault runs are five independent fault draws, not fifteen. Both detection violations
  come from one of them (seed 1004, Sections 6.5 and 6.7).
- Falsification runs without perception, on the small map and with tuning seeds. Wind is not searched, because
  the simulator has no wind parameter in the search space yet.
- In falsification, a failed scout with silent drift flies straight back to its launch pad. This simulator choice
  produces all NFZ counterexamples; other failure behaviours (drifting with the wind, falling) are not modelled.
- The chosen rendering (`camera`) pastes people into each frame sharper than the ground around them, which may
  make them easier to detect than in a real camera image. It was chosen on tuning seeds by frame F1, not checked
  against real drone footage.
- $T_{\max}$ is calibrated from the same system it then judges.
- The detector is trained on HERIDAL (Croatian terrain), while the simulator composites crops onto New Zealand
  orthophotos, so there is a domain gap.
- At most one failure per run.
- Victim recall in the simulated missions is low (Section 6.4). The confirmation rules and the reporting
  probability were not re-tuned for the trained detector, and the confidence model was fitted on tuning missions
  that ran longer than the small-map held-out missions. These choices were fixed before the held-out runs and
  deliberately left unchanged afterwards, so the reported recall reflects them.
- The detection specification measures its bound from the failure itself, so it counts failures hidden by a
  blackout as violations even though no heartbeat detector could see them (Sections 4.6 and 6.5).

## 7. Conclusion

We built a heterogeneous UAV swarm for simulated search and rescue whose requirements are written in STL,
monitored with quantitative robustness on every run, and falsification-tested over scenario, fault and radio
parameters. Some parts are formal:

- the meaning of every robustness value;
- every counterexample, which can be replayed;
- the connectivity of search regions;
- the barrier-function invariant, under stated assumptions.

Everything else (coverage, victim recall, the frequency of violations) is empirical simulation evidence, and we
report it as such. On the held-out simulated missions, separation, NFZ, reassignment, communication recovery and
no-false-failure held in every run, and every run met its coverage deadline. The failure-detection bound failed
only when the failure happened during a radio blackout. A paired no-reassignment ablation (sensor model) lost
coverage in every pair, which supports reassignment as the mechanism behind fault-tolerant coverage, although five
fault draws are too few for a strong statistical claim. Victim recall stayed low at moderate precision, a gap between
the detector on real photos and the simulated mission pipeline that we report as a limitation.

Falsification on the simulator found two controller defects: a loss of separation against an uncontrolled failed
scout, and a false failure declaration after a short blackout. We fixed both (the first with the braking-distance
barrier of [30]), and the same falsification budget found neither again. The remaining design lesson is the heartbeat limitation. A
timeout-based failure detector cannot separate a failed scout from a broken link, and the detection
counterexamples make this concrete. Future work:

- a blackout-aware failure detector;
- falsification with perception in the loop and wind in the search space;
- hardware-in-the-loop tests.

## Team Contributions

| Member | Contributions |
|---|---|
| Team Member 1 | TODO(team) |
| Team Member 2 | TODO(team) |
| Team Member 3 | TODO(team) |
| Team Member 4 | TODO(team) |
| Team Member 5 | TODO(team) |

## AI-Use Declaration

As the course requires, we declare our use of AI tools. We used Claude Code (Anthropic) throughout the project.
A coordinating agent managed specialist subagents, which carried out:

- the research reports;
- most of the code in `swarm/`, and its tests;
- the figures;
- the first draft of this report.

Every AI contribution is recorded, with date, purpose and the files affected, in `AI_LOG.md` in the repository.
Every result number in this report is computed by scripts from the result files and checked by
`make report-check`; no result was typed by an AI or a person. References were found and checked against their
sources during the research phase. TODO(team): state which parts each team member reviewed, rewrote or wrote
without AI assistance.

## References

[1] Lyu et al., "Unmanned Aerial Vehicles for Search and Rescue: A Survey," *Remote Sensing*, 2023. doi:10.3390/rs15133266.

[2] Peña Queralta et al., "Collaborative Multi-Robot Search and Rescue: Planning, Coordination, Perception, and Active Vision," *IEEE Access*, 2020. doi:10.1109/ACCESS.2020.3030190.

[3] O. Maler and D. Nickovic, "Monitoring Temporal Properties of Continuous Signals," in *FORMATS/FTRTFT 2004*, 2004. doi:10.1007/978-3-540-30206-3_12.

[4] A. Donzé and O. Maler, "Robust Satisfaction of Temporal Logic over Real-Valued Signals," in *FORMATS 2010*, 2010. doi:10.1007/978-3-642-15297-9_9.

[5] Bartocci et al., "Specification-Based Monitoring of Cyber-Physical Systems: A Survey on Theory, Tools and Applications," in *Lectures on Runtime Verification*, 2018. doi:10.1007/978-3-319-75632-5_5.

[6] D. Nickovic and T. Yamaguchi, "RTAMT: Online Robustness Monitors from STL," in *ATVA 2020*, 2020. doi:10.1007/978-3-030-59152-6_34.

[7] Deshmukh et al., "Robust Online Monitoring of Signal Temporal Logic," *Formal Methods in System Design*, 2017.

[8] Annapureddy et al., "S-TaLiRo: A Tool for Temporal Logic Falsification for Hybrid Systems," in *TACAS 2011*, 2011.

[9] Thibeault et al., "PSY-TaLiRo: A Python Toolbox for Search-Based Test Generation for Cyber-Physical Systems," arXiv, 2021. doi:10.48550/ARXIV.2106.02200.

[10] Corso et al., "A Survey of Algorithms for Black-Box Safety Validation of Cyber-Physical Systems," *Journal of Artificial Intelligence Research*, 2021. doi:10.1613/jair.1.12716.

[11] Menghi et al., "ARCH-COMP 2023 Category Report: Falsification," in *ARCH23*, 2023. doi:10.29007/6nqs.

[12] Scherer et al., "An Autonomous Multi-UAV System for Search and Rescue," in *DroNet '15*, 2015. doi:10.1145/2750675.2750683.

[13] Alotaibi et al., "LSAR: Multi-UAV Collaboration for Search and Rescue Missions," *IEEE Access*, 2019. doi:10.1109/ACCESS.2019.2912306.

[14] Maza et al., "Experimental Results in Multi-UAV Coordination for Disaster Management and Civil Security Applications," *Journal of Intelligent and Robotic Systems*, 2011. doi:10.1007/s10846-010-9497-5.

[15] Bourgault et al., "Optimal Search for a Lost Target in a Bayesian World," in *Field and Service Robotics (FSR 2003)*, 2003. doi:10.1007/10991459_21.

[16] B. Gerkey and M. Matarić, "A Formal Analysis and Taxonomy of Task Allocation in Multi-Robot Systems," *The International Journal of Robotics Research*, 2004. doi:10.1177/0278364904045564.

[17] Dias et al., "Market-Based Multirobot Coordination: A Survey and Analysis," *Proceedings of the IEEE*, 2006.

[18] Choi et al., "Consensus-Based Decentralized Auctions for Robust Task Allocation," *IEEE Transactions on Robotics*, 2009. doi:10.1109/TRO.2009.2022423.

[19] H. Choset and P. Pignon, "Coverage Path Planning: The Boustrophedon Cellular Decomposition," in *FSR '97*, 1997.

[20] E. Galceran and M. Carreras, "A Survey on Coverage Path Planning for Robotics," *Robotics and Autonomous Systems*, 2013. doi:10.1016/j.robot.2013.09.004.

[21] Kapoutsis et al., "DARP: Divide Areas Algorithm for Optimal Multi-Robot Coverage Path Planning," *Journal of Intelligent & Robotic Systems*, 2017. doi:10.1007/s10846-016-0461-x.

[22] L. Parker, "ALLIANCE: An Architecture for Fault Tolerant Multirobot Cooperation," *IEEE Transactions on Robotics and Automation*, 1998.

[23] T. Chandra and S. Toueg, "Unreliable Failure Detectors for Reliable Distributed Systems," *Journal of the ACM*, 1996. doi:10.1145/226643.226647.

[24] Pant et al., "Fly-by-Logic: Control of Multi-Drone Fleets with Temporal Logic Objectives," in *ICCPS 2018*, 2018. doi:10.1109/ICCPS.2018.00026.

[25] Raman et al., "Model Predictive Control with Signal Temporal Logic Specifications," in *53rd IEEE CDC*, 2014. doi:10.1109/CDC.2014.7039363.

[26] Tuncali et al., "Application of Falsification Methods on the UxAS System," talk, NASA Formal Methods Symposium (NFM 2018), 2018.

[27] Božić-Štulić et al., "Deep Learning Approach in Aerial Imagery for Supporting Land Search and Rescue Missions," *International Journal of Computer Vision*, 2019. doi:10.1007/s11263-019-01177-1.

[28] Redmon et al., "You Only Look Once: Unified, Real-Time Object Detection," in *CVPR 2016*, 2016. doi:10.1109/CVPR.2016.91.

[29] Jocher et al., "Ultralytics YOLOv8," software, https://github.com/ultralytics/ultralytics, 2023.

[30] L. Wang, A. D. Ames and M. Egerstedt, "Safety Barrier Certificates for Collisions-Free Multirobot Systems," *IEEE Transactions on Robotics*, vol. 33, no. 3, pp. 661–674, 2017. doi:10.1109/TRO.2017.2659727.

<!-- references.bib header: DOIs were not machine-resolved; run a link check on every doi/url before
submission. Given names are given only where the bib has them. -->

## Appendix A: Reproduction

```
make check                       # tests, monitors on synthetic traces, stats-check self-test, report check
make calibrate                   # T_max per map size on tuning seeds
make eval                        # held-out matrix -> results/matrix.csv, results/plots/
make falsify SIM=swarm.formal.sim_adapter OUT=runs/falsify_sim SIM_SEED=0
make demo                        # one small mission with a scout failure -> runs/demo/demo.mp4
python -m swarm.experiments.ablation --split held_out --out results/ablation   # coordination ablation (Section 6.7)
```
