"""Every coordination tuning knob in one place, with where its default comes from.

Values tagged TUNE are tuning parameters: change them on tuning seeds only (docs/TARGETS.md rule 3),
then freeze before held-out runs. Values tagged DECISION come from docs/PLAN.md section 9 or the team
decisions in the coordination brief and must not be changed by agents.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from swarm.interfaces import ScenarioConfig


@dataclass(frozen=True)
class CoordParams:
    # ---- grid / coverage
    cell_m: float = 10.0            # the simulator's grid (swarm.sim.scenario.CELL_M); GridMap takes it from the
                                    # PublicScenario, this copy is informational
    cover_r_m: float = 15.0         # planning footprint radius: a cell counts as imaged when its centre is within
                                    # this of the scout at survey altitude. 18.2 m (half the footprint SHORT side
                                    # at 40 m) minus ~3 m for GNSS error; with 10 m cells it covers a 3 x 3 block,
                                    # so lanes 3 cells (30 m) apart tile the map (planner.LANE_CELLS)
    nfz_margin_m: float = 15.0      # DECISION (coordinator, Dec 5): planned paths keep >= 15 m from NFZ polygons
    nfz_extra_m: float = 2.0        # extra centre clearance: segment dip between centres + corner cut (gridmap.py)
    alt_tol_m: float = 5.0          # a position counts for coverage only within +-alt_tol of survey altitude
    survey_alt_m: float = 40.0      # from CameraSpec.survey_alt_m
    coord_alt_m: float = 60.0       # from ScenarioConfig.coord_alt_m (altitude layering)
    cruise_mps: float = 8.0         # from ScenarioConfig.v_max_mps
    accel_mps2: float = 4.0         # from ScenarioConfig.a_max_mps2 (used for corner slow-down)
    climb_mps: float = 3.0
    land_mps: float = 2.0
    arrive_m: float = 1.5           # waypoint reached radius
    corner_r_m: float = 3.0         # allowed turn radius at a 90-degree corner (sets corner speed)
    vel_lag_s: float = 0.6          # autopilot velocity time constant (swarm/sim/kinematics.py TAU_V); braking
                                    # for corners starts |v| * lag earlier
    # ---- comms / heartbeat (DECISION: 5 Hz telemetry heartbeat, 3 s timeout)
    telemetry_hz: float = 5.0
    hb_timeout_s: float = 3.0
    hb_others_window_s: float = 1.0  # "other scouts still heard" = heard within this window (see heartbeat.py)
    link_timeout_s: float = 3.0     # scout: no coordinator message for this long => link lost
    task_resend_s: float = 0.2      # coordinator resends current task(s) at 5 Hz (doubles as beacon)
    tag_copies: int = 5             # each tag is sent this many times while the link is up (no TagAck in
    tag_copy_period_s: float = 1.0  # interfaces.py); the coordinator dedups by tag_id
    # ---- tag fusion (docs/research/03-geotagging.md section 6.2; spikes/geotag/fusion_sim.py)
    gate_chi2: float = 9.21         # chi2(2 dof) 99 %
    tau_lo: float = 0.15            # DECISION: rejected <= 0.15
    tau_hi: float = 0.85            # DECISION: confirmed >= 0.85
    report_p: float = 0.5           # DECISION: final victim list >= 0.5
    confirm_sigma_m: float = 1.6    # TUNE. CONFIRMED also needs sqrt(lambda_max(P)) <= this. 03 section 6.2 used
                                    # 1.5 m with the overconfident per-look fusion; with the bias-aware fusion
                                    # two independent GPS groups give 2.12/sqrt(2) = 1.50x m, so 1.6 m means
                                    # "seen by two independent scouts/passes" (chosen on harness tuning seeds)
    gps_sigma_m: float = 2.5 / 1.1774  # from NoiseProfile.gnss_sigma_xy_m (decision 3)
    gps_group_gap_s: float = 120.0  # 2 x NoiseProfile.gnss_tau_s: looks further apart count as independent
    base_rate_pi: float = 0.42      # TUNE. Base rate of true looks in the calibration set (fusion_sim: 0.42)
    neg_llr: float = -2.80          # TUNE. log(1-Pd_look) - log(1-q_look) (fusion_sim tuning seeds: -2.80)
    l_clamp: float = 6.0
    look_llr_floor_to_miss: bool = True  # an associated look never counts as stronger evidence against a
                                         # track than a pass with no tag (neg_llr). Deviation from fusion_sim:
                                         # stops one-off clutter tags inside the gate from killing a victim
                                         # track (the failure mode noted in 03 section 7). Chosen on harness
                                         # tuning seeds.
    view_margin_m: float = 5.0      # negative evidence only if the track is this far inside the footprint
    neg_grace_s: float = 8.0        # wait after a pass before booking a miss (tag close 3 s + delivery)
    neg_min_view_s: float = 2.0     # a pass books a miss only if the track stayed in view this long
                                    # (>= 2 frames at the 1 Hz evaluation camera rate)
    # ---- confirmation tasks (T-COORD-3)
    confirm_alt_m: float = 25.0     # TUNE. 03 section 6.2: revisit at 25 m
    confirm_hover_s: float = 5.0    # 03 section 6.2: hover about 5 frames
    max_confirms_per_track: int = 2
    confirm_min_age_s: float = 15.0  # TUNE. let the overlapping next lane look first
    confirm_grace_s: float = 8.0    # after a confirm hover, wait this long for its tag before a miss
    confirm_seen_penalty_s: float = 30.0  # prefer a scout that has not seen the track (independent GPS error)
    # Confirm budget with perception on (coordination fix, Dec 5, sensor stand-in on tuning seeds 0-4, small +
    # medium, fault none + high): every look can open a new TENTATIVE track (transit and confirm-hover frames
    # too), so confirm work had no bound. Before: 0/20 runs ended by mission_complete; 30-97 confirm tasks per
    # run, about 9 % aimed at a true victim; sweep detours stretched medium coverage to 1450-2094 s.
    confirm_max_detour_s: float = 0.0   # TUNE. a scout that is still sweeping takes confirm tasks only if the
                                        # detour (out + back + hover + descend/climb) is at most this. 0 = never
                                        # (was 30 s): only scouts that finished their sweep take confirm tasks
    confirm_deadline_margin_s: float = 30.0
    confirm_min_conf: float = 0.35  # TUNE. only TENTATIVE tracks with conf >= this get confirm tasks (below
                                    # report_p = 0.5, so no reported track is skipped; was 0)
    confirm_drain_s: float = 240.0  # TUNE. once the coordinator's map is fully covered, new confirm tasks are
                                    # issued for at most this long; then open ones finish and the mission ends
                                    # (bounded drain; 120 s gave lower precision on the same tuning runs)
    alloc_period_s: float = 1.0
    # ---- separation (CBF). d_min comes from ScenarioConfig.d_min_m
    d_min_m: float = 2.0
    r_safe_margin_m: float = 3.0    # TUNE. r_safe = d_min + margin (latency, accel limit, tracking error)
    cbf_gamma: float = 1.0
    cbf_activate_m: float = 30.0
    cbf_bias_gain: float = 0.3      # deterministic right-hand bias against symmetric deadlock
    sense_range_m: float = 50.0     # neighbour state comes from local sensing within this range
    # Safety fix (Dec 6, after real-simulator falsification, runs/falsify_real separation counterexamples):
    # braking-distance barrier that accounts for the airframe's velocity lag and acceleration limit (cbf.py
    # docstring, mode "braking"). Values are design choices from the simulator's documented model, not tuned.
    cbf_mode: str = "braking"       # "braking" (since the fix) | "velocity" (original single-integrator barrier)
    cbf_brake_mps2: float = 2.5     # a_b: deceleration the barrier plans with. kappa * accel_mps2 = 3.68 m/s^2 is
                                    # what a held command can deliver; 1.2 m/s^2 left for wind gusts (simulator:
                                    # stationary std 0.47 m/s^2, swarm/sim/kinematics.py)
    cbf_brake_gamma: float = 1.0    # 1/s, class-K gain on the braking barrier h (units m/s)
    cbf_brake_activate_m: float = 50.0  # rows for every sensed neighbour (= sense_range_m): at 8 m/s each the
                                        # braking distance plus r_safe needs up to about 56 m
    ctrl_dt_s: float = 0.1          # control tick (interfaces.TRACE_DT_S): a command is held this long
    # ---- partition
    partition_iters: int = 400
    partition_tol: float = 0.01
    # ---- replanning (DECISION: one strategy fixed in advance, no per-run picking)
    replan_strategy: str = "global"  # repartition ALL uncovered reachable cells among alive scouts
    rebalance_min_cells: int = 6    # TUNE. idle scout + this many uncovered cells -> global replan
    rebalance_period_s: float = 20.0
    rebalance_gain: float = 0.8     # TUNE. adopt an idle rebalance only if est. makespan < gain x current remaining
    max_rebalances: int = 10
    # ---- ablation switches (swarm/experiments/ablation.py). The defaults are the evaluated controller; only the
    # coordination ablation sets them to False. Not tuning parameters.
    replan_on_failure: bool = True  # False: a heartbeat-declared failure (or a rejoin) never triggers a replan, so
                                    # the failed scout keeps its search task and its cells stay orphaned
    rebalance: bool = True          # False: no idle rebalancing (_mop_up); with replan_on_failure=False this is a
                                    # static partition that is never changed after takeoff

    @property
    def r_safe_m(self) -> float:
        return self.d_min_m + self.r_safe_margin_m

    @staticmethod
    def from_scenario(cfg: ScenarioConfig, **overrides) -> "CoordParams":
        p = CoordParams(
            survey_alt_m=cfg.camera.survey_alt_m, coord_alt_m=cfg.coord_alt_m, cruise_mps=cfg.v_max_mps,
            accel_mps2=cfg.a_max_mps2, telemetry_hz=cfg.comms.telemetry_hz,
            hb_timeout_s=cfg.comms.heartbeat_timeout_s, d_min_m=cfg.d_min_m,
            gps_sigma_m=cfg.noise.gnss_sigma_xy_m, gps_group_gap_s=2.0 * cfg.noise.gnss_tau_s)
        return replace(p, **overrides)


def footprint_half_short_m(alt_m: float, width_px: int = 1280, height_px: int = 960,
                           hfov_deg: float = 62.4) -> float:
    """Half of the short side of a nadir camera footprint at altitude alt_m (CameraSpec defaults)."""
    f = (width_px / 2) / math.tan(math.radians(hfov_deg / 2))
    return alt_m * (height_px / 2) / f
