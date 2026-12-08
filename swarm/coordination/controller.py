"""Per-tick controllers: the coordinator drone and the scout-side policy.

Contract (see README.md): the simulator calls `step(...)` once per tick for every alive drone, passing the
sim time and the messages its comms channel delivered to that drone this tick. Each controller returns
the messages to hand to the channel and a velocity command (ENU m/s, already passed through the CBF
separation filter). Controllers never read ground truth and never use wall-clock time.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from swarm.interfaces import COORD_ID, SCOUT_IDS, Event, ScenarioConfig, Status, Tag, Task, TaskAck, Telemetry

from .allocator import BIG, confirm_cost_matrix, hungarian
from .cbf import cbf_filter
from .coverage import CoverageMap
from .gridmap import GridMap
from .heartbeat import HeartbeatMonitor
from .motion import follow
from .params import CoordParams, footprint_half_short_m
from .planner import cells_to_waypoints, plan_global_replan, plan_initial, plan_transit
from .tagstore import TagStore

SWEEPING = (Status.SWEEP, Status.TRANSIT, Status.IDLE, Status.HOLD_NO_LINK)


@dataclass(frozen=True)
class Outbound:
    """A message handed to the comms channel. dst is a drone id (SCOUT_IDS or COORD_ID)."""
    dst: str
    msg: object


@dataclass
class ControlOutput:
    velocity: tuple                                   # (vx, vy, vz) ENU m/s, CBF-filtered
    messages: list = field(default_factory=list)      # [Outbound]
    events: list = field(default_factory=list)        # [interfaces.Event]
    status: Optional[Status] = None


def _filter(params: CoordParams, v_des, neighbours, vz_max, v_self=None):
    """neighbours: [(rel_pos, vel)] with rel_pos = p_neighbour - p_self (local sensing). v_self: own velocity
    (needed by the braking-distance barrier, params.cbf_mode == "braking")."""
    near = [(np.asarray(rp, float), np.asarray(vv, float)) for rp, vv in neighbours
            if np.linalg.norm(rp) <= params.sense_range_m]
    extra = {}
    if params.cbf_mode == "braking" and v_self is not None:
        extra = dict(v_self=v_self, a_brake=params.cbf_brake_mps2, a_max=params.accel_mps2, tau_v=params.vel_lag_s,
                     dt=params.ctrl_dt_s, brake_gamma=params.cbf_brake_gamma,
                     brake_activate_m=params.cbf_brake_activate_m)
    v, info = cbf_filter(np.zeros(3), v_des, near, r_safe=params.r_safe_m, gamma=params.cbf_gamma,
                         v_max=params.cruise_mps, vz_max=vz_max, activate_m=params.cbf_activate_m,
                         bias_gain=params.cbf_bias_gain, **extra)
    return tuple(float(a) for a in v), info


# ====================================================================== coordinator
@dataclass
class _ScoutView:
    pos: tuple
    t_tel: float = -1e9
    seq: int = -1
    status: Optional[Status] = None
    task_id: Optional[str] = None
    path_index: int = 0
    progress: dict = field(default_factory=dict)      # task_id -> max path_index reported


class CoordinatorController:
    """Coordinator drone logic: tag fusion, coverage map, partition + sweeps, confirm allocation,
    heartbeat failure handling with global replanning, station keeping at its altitude layer."""

    def __init__(self, cfg: ScenarioConfig, grid: GridMap, scout_starts: dict, coord_start,
                 params: Optional[CoordParams] = None, scout_ids=None):
        self.cfg = cfg
        self.p = params or CoordParams.from_scenario(cfg)
        self.grid = grid
        self.ids = list(scout_ids or SCOUT_IDS[: cfg.n_scouts])
        self.rng = np.random.default_rng(cfg.seed)
        self.cov = CoverageMap(grid, self.p.survey_alt_m, self.p.alt_tol_m, self.p.cover_r_m)
        self.tags = TagStore(self.p)
        self.hb = HeartbeatMonitor(self.ids, self.p.hb_timeout_s, t0=0.0, others_window_s=self.p.hb_others_window_s)
        self.views = {s: _ScoutView(pos=(float(scout_starts[s][0]), float(scout_starts[s][1]), 0.0)) for s in self.ids}
        self.epoch = 0
        self.search_tasks: dict = {}
        self.confirms: dict = {}           # task_id -> dict(task, track_id, scout, t_issue, deadline, t_ack, t_done)
        self.acks: dict = {}               # task_id -> first ack time (coordinator clock)
        self.events: list = []
        self.n_confirm = 0
        self.n_mopup = 0
        self.last_replan_t = -1e9
        self.next_send_t = 0.0
        self.next_alloc_t = 0.0
        self.mission_complete = False
        self.t_cov_done: Optional[float] = None    # first time the coordinator's map had no uncovered cell
        self.started = False
        self.coord_start = tuple(float(v) for v in coord_start)
        self.station_xy = grid.center(grid.nearest_fly_cell(grid.n_cols * grid.cell_m / 2,
                                                            grid.n_rows * grid.cell_m / 2))
        self._route: list = []
        self._route_planned = False
        self._scout_starts = dict(scout_starts)
        self._rejoined: list = []
        self._airborne = False
        self._vel = np.zeros(3)
        self._last_cmd = np.zeros(3)

    # ------------------------------------------------------------------ public
    def step(self, t: float, inbox: list, own_pos, neighbours=()) -> ControlOutput:
        ev: list = []
        if not self.started:
            self.started = True
            plan = plan_initial(self.grid, {s: self._scout_starts[s] for s in self.ids}, self.rng,
                                iters=self.p.partition_iters, tol=self.p.partition_tol)
            ev += self._issue_search(t, plan, reason="initial", failed=[])
        ev += self._ingest(t, inbox)
        ev += self.tags.process_pending_negative(t)
        failed, hb_ev = self.hb.check(t)
        ev += hb_ev
        for s in failed:
            ev.append(Event(t=t, type="scout_declared_failed", actor="c", details={"scout": s, "declared_by": "hb_timeout"}))
        if (failed or self._rejoined) and self.p.replan_on_failure:
            ev += self._replan(t, reason="failure" if failed else "rejoin", failed=failed)
        self._rejoined = []
        ev += self._confirm_bookkeeping(t)
        if t >= self.next_alloc_t:
            self.next_alloc_t = t + self.p.alloc_period_s
            ev += self._allocate_confirms(t)
            ev += self._mop_up(t)
        ev += self._check_complete(t)
        msgs = self._outgoing(t)
        vel = self._own_velocity(own_pos, neighbours)
        self.events += ev
        return ControlOutput(velocity=vel, messages=msgs, events=ev, status=None)

    def victim_list(self) -> list:
        return self.tags.final_list()

    def coverage_fraction(self) -> float:
        return self.cov.fraction()

    # ------------------------------------------------------------------ inbox
    def _ingest(self, t: float, inbox: list) -> list:
        ev: list = []
        tags = []
        self._rejoined = []
        for m in inbox:
            if isinstance(m, Telemetry):
                ev += self._on_telemetry(t, m)
            elif isinstance(m, TaskAck):
                if self.hb.heard(m.drone_id, t):
                    self._rejoin(t, m.drone_id, ev)
                if m.task_id not in self.acks and self._task_known(m.task_id, m.epoch):
                    self.acks[m.task_id] = t
                    c = self.confirms.get(m.task_id)
                    if c is not None:
                        c["t_ack"] = m.t
            elif isinstance(m, Tag):
                if self.hb.heard(m.scout_id, t):
                    self._rejoin(t, m.scout_id, ev)
                tags.append(m)
        ev += self.tags.ingest(tags, t)
        return ev

    def _task_known(self, task_id, epoch) -> bool:
        st = [k for k in self.search_tasks.values() if k.task_id == task_id and k.epoch == epoch]
        return bool(st) or task_id in self.confirms

    def _rejoin(self, t, sid, ev):
        ev.append(Event(t=t, type="scout_rejoin", actor="c", details={"scout": sid}))
        self._rejoined.append(sid)

    def _on_telemetry(self, t: float, m: Telemetry) -> list:
        ev: list = []
        sid = m.drone_id
        if sid not in self.views:
            return ev
        if self.hb.heard(sid, t):
            self._rejoin(t, sid, ev)
        v = self.views[sid]
        if m.seq <= v.seq:
            return ev                                            # reordered / stale
        prev_pos, prev_t, prev_status = v.pos, v.t_tel, v.status
        v.pos, v.t_tel, v.seq, v.status = (m.est_x, m.est_y, m.est_z), m.t, m.seq, m.status
        v.task_id, v.path_index = m.task_id, m.path_index
        # coverage from the reported position (+ the segment from the previous report if recent)
        sweeping = m.status in SWEEPING
        if sweeping:
            self.cov.mark_point(m.est_x, m.est_y, m.est_z)
            if prev_status in SWEEPING and m.t - prev_t <= 2.0:
                self.cov.mark_segment(prev_pos, v.pos)
        # coverage fill-in from path_index (store-and-forward after a blackout or lost telemetry)
        st = self.search_tasks.get(sid)
        if st is not None and m.task_id == st.task_id:
            k0 = v.progress.get(st.task_id, 0)
            if m.path_index > k0:
                wps = st.waypoints
                for j in range(max(k0 - 1, 0), min(m.path_index - 1, len(wps) - 1)):
                    self.cov.mark_segment(wps[j], wps[j + 1])
                v.progress[st.task_id] = m.path_index
        # sweep negative evidence windows
        self.tags.observe_pass(sid, m.est_x, m.est_y, m.est_z, m.t,
                               sweeping=sweeping and self.cov.at_survey_alt(m.est_z))
        # confirm completion
        for tid, c in self.confirms.items():
            if c["scout"] != sid or c["t_done"] is not None:
                continue
            if m.task_id == tid and m.path_index >= len(c["task"].waypoints):
                c["t_done"] = m.t
            elif c["t_ack"] is not None and m.t > c["t_ack"] and m.task_id != tid and m.status != Status.CONFIRM:
                c["t_done"] = m.t
        return ev

    # ------------------------------------------------------------------ planning
    def _issue_search(self, t: float, plan, reason: str, failed: list) -> list:
        self.epoch += 1
        self.last_replan_t = t
        ev = []
        for s in plan.order:
            wps = cells_to_waypoints(self.grid, plan.paths[s], self.p.survey_alt_m) if len(plan.paths[s]) > 1 else ()
            task = Task(task_id=f"S{self.epoch}-{s}", epoch=self.epoch, kind="search", assigned_scout=s,
                        issued_at=t, waypoints=wps)
            self.search_tasks[s] = task
            ev.append(Event(t=t, type="task_assigned", actor="c", details={
                "task_id": task.task_id, "kind": "search", "scout": s, "epoch": self.epoch,
                "n_waypoints": len(wps), "n_cells": int(len(set(plan.paths[s])))}))
        for s in list(self.search_tasks):
            if s not in plan.order:
                del self.search_tasks[s]
        if reason != "initial":
            ev.append(Event(t=t, type="reassigned", actor="c", details={
                "reason": reason, "failed": failed, "epoch": self.epoch, "scouts": plan.order,
                "n_todo": plan.info.get("n_todo"), "loads": plan.info.get("loads"),
                "imbalance": round(plan.info.get("imbalance", 0.0), 4)}))
        return ev

    def _replan(self, t: float, reason: str, failed: list, plan=None) -> list:
        """The one fixed replanning strategy ("global"): repartition all uncovered reachable cells among the
        alive scouts from their last reported positions; bump the epoch. Confirm tasks held by failed
        scouts go back to the pool in the same event; other open confirm tasks are re-stamped with the new
        epoch so their scouts keep them."""
        ev = []
        alive = self.hb.alive()
        returned = []
        for tid, c in list(self.confirms.items()):
            if c["t_done"] is None and c["scout"] not in alive:
                tr = self.tags.track(c["track_id"])
                if tr is not None:
                    tr.confirm_pending = None
                    tr.confirm_tasks = max(0, tr.confirm_tasks - 1)
                returned.append(tid)
                del self.confirms[tid]
        if not alive:
            return ev
        if plan is None:
            positions = {s: self.views[s].pos for s in alive}
            plan = plan_global_replan(self.grid, self.cov.uncovered(), positions,
                                      iters=self.p.partition_iters, tol=self.p.partition_tol)
        ev += self._issue_search(t, plan, reason=reason, failed=failed)
        for c in self.confirms.values():
            c["task"] = replace(c["task"], epoch=self.epoch)
        ev[-1].details["confirms_returned_to_pool"] = returned
        return ev

    def _mop_up(self, t: float) -> list:
        """Idle rebalancing with the same global strategy: when an alive scout has finished its search
        task while reachable cells are still uncovered in the coordinator's map, replan the remainder.
        Triggered if the remainder is >= rebalance_min_cells, or if every alive scout is idle."""
        if not self.p.rebalance:
            return []
        alive = self.hb.alive()
        if not alive or self.n_mopup >= self.p.max_rebalances or t - self.last_replan_t < self.p.rebalance_period_s:
            return []
        n_unc = int(self.cov.uncovered().sum())
        if n_unc == 0:
            return []
        idle = []
        for s in alive:
            v = self.views[s]
            st = self.search_tasks.get(s)
            if st is not None and v.status in (Status.IDLE, Status.HOLD_NO_LINK) and v.task_id in (None, st.task_id) \
                    and t - v.t_tel <= 1.5:
                idle.append(s)
        if not idle or (n_unc < self.p.rebalance_min_cells and len(idle) < len(alive)):
            return []
        # same global strategy, adopted only if it is predicted to finish sooner than the current tasks
        # (otherwise idle scouts re-route a busy scout every period and it never finishes: seen on a tuning seed)
        positions = {s: self.views[s].pos for s in alive}
        plan = plan_global_replan(self.grid, self.cov.uncovered(), positions,
                                  iters=self.p.partition_iters, tol=self.p.partition_tol)
        new_s = max(plan.info["path_cost"]) * self.grid.cell_m / self.p.cruise_mps
        cur_s = max(self._remaining_s(s) for s in alive) if len(idle) < len(alive) else float("inf")
        if new_s >= self.p.rebalance_gain * cur_s:
            self.last_replan_t = t                    # re-evaluate after another period
            return []
        self.n_mopup += 1
        ev = self._replan(t, reason="rebalance", failed=[], plan=plan)
        ev[-1].details.update(est_makespan_s=round(new_s, 1), est_current_s=round(min(cur_s, 1e9), 1))
        return ev

    def _remaining_s(self, s: str) -> float:
        """Rough remaining flight time of scout s on its search task (path from its reported progress)."""
        st, v = self.search_tasks.get(s), self.views[s]
        if st is None or v.task_id != st.task_id or v.path_index >= len(st.waypoints):
            return 0.0
        pts = [v.pos[:2]] + [w[:2] for w in st.waypoints[max(v.path_index, 0):]]
        d = sum(float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(pts, pts[1:]))
        return d / self.p.cruise_mps

    # ------------------------------------------------------------------ confirm tasks
    def _confirm_bookkeeping(self, t: float) -> list:
        ev = []
        for tid in sorted(self.confirms):
            c = self.confirms[tid]
            tr = self.tags.track(c["track_id"])
            if c["t_done"] is not None and t >= c["t_done"] + self.p.confirm_grace_s:
                old = c["state_at_issue"]
                positive = self.tags.had_look(c["track_id"], c["scout"], c["t_issue"], t, task_id=tid)
                if not positive and tr is not None and c["in_view"]:
                    ev += self.tags.apply_negative(c["track_id"], t, "confirm_miss", task_id=tid)
                if tr is not None:
                    tr.confirm_pending = None
                ev.append(Event(t=t, type="confirm_result", actor="c", details={
                    "task_id": tid, "track_id": c["track_id"], "scout": c["scout"], "positive": positive,
                    "old_state": old, "new_state": tr.state.value if tr else None,
                    "conf_at_issue": round(c["conf_at_issue"], 4), "conf": round(tr.conf, 4) if tr else None}))
                del self.confirms[tid]
            elif c["t_done"] is None and t > c["deadline"]:
                if tr is not None:
                    tr.confirm_pending = None
                ev.append(Event(t=t, type="confirm_timeout", actor="c", details={"task_id": tid, "scout": c["scout"]}))
                del self.confirms[tid]
        return ev

    def _drain_over(self, t: float) -> bool:
        """True once coverage is complete and the post-coverage confirm window (confirm_drain_s) has passed."""
        return self.t_cov_done is not None and t - self.t_cov_done >= self.p.confirm_drain_s

    def _allocate_confirms(self, t: float) -> list:
        if self._drain_over(t):
            return []
        busy = {c["scout"] for c in self.confirms.values()}
        free = []
        for s in self.hb.alive():
            v = self.views[s]
            st = self.search_tasks.get(s)
            if s in busy or v.status not in (Status.SWEEP, Status.IDLE) or t - v.t_tel > 1.5:
                continue
            if st is not None and st.task_id not in self.acks:
                continue
            free.append((s, v.pos[:2]))
        if not free:
            return []
        cands = []
        for tr in self.tags.tracks:
            if self.tags.needs_confirm(tr, t):
                hover, in_view = self._confirm_hover(float(tr.x[0]), float(tr.x[1]))
                if in_view:                       # a hover that cannot see the target would prove nothing
                    cands.append((tr, hover))
        if not cands:
            return []
        cands.sort(key=lambda th: (-(th[0].conf * (1 - th[0].conf)), th[0].track_id))
        cands = cands[: 3 * len(free)]
        hovers = [h for _, h in cands]
        cands = [tr for tr, _ in cands]
        hover_s = self.p.confirm_hover_s + 2.0 * abs(self.p.survey_alt_m - self.p.confirm_alt_m) / self.p.climb_mps
        C = confirm_cost_matrix(self.grid, free, [h[:2] for h in hovers], self.p.cruise_mps, hover_s,
                                [set(tr.scouts_seen) for tr in cands], self.p.confirm_seen_penalty_s)
        for i, (s, _) in enumerate(free):                      # sweeping scouts: bounded detours only
            if self.views[s].status == Status.SWEEP:
                seen_pen = np.array([self.p.confirm_seen_penalty_s if s in tr.scouts_seen else 0.0 for tr in cands])
                C[i, (C[i] - seen_pen) > self.p.confirm_max_detour_s] = BIG
        ev = []
        for i, j in hungarian(C):
            s, tr = free[i][0], cands[j]
            tx, ty = float(tr.x[0]), float(tr.x[1])
            hover, in_view = hovers[j], True
            self.n_confirm += 1
            tid = f"C{self.n_confirm:04d}-{s}"
            task = Task(task_id=tid, epoch=self.epoch, kind="confirm", assigned_scout=s, issued_at=t,
                        waypoints=(hover,), target_xy=(tx, ty), target_track_id=tr.track_id)
            tr.confirm_pending = tid
            tr.confirm_tasks += 1
            self.confirms[tid] = {"task": task, "track_id": tr.track_id, "scout": s, "t_issue": t,
                                  "deadline": t + 2.0 * C[i, j] + self.p.confirm_deadline_margin_s,
                                  "t_ack": None, "t_done": None, "in_view": in_view,
                                  "state_at_issue": tr.state.value, "conf_at_issue": tr.conf}
            ev.append(Event(t=t, type="task_assigned", actor="c", details={
                "task_id": tid, "kind": "confirm", "scout": s, "epoch": self.epoch, "track_id": tr.track_id,
                "track_state": tr.state.value, "conf": round(tr.conf, 4), "hover": [round(h, 2) for h in hover]}))
        return ev

    def _confirm_hover(self, tx: float, ty: float) -> tuple:
        """Hover point for a confirm look at target (tx, ty) that respects the NFZ margin: directly above the
        target at confirm_alt if that point is safe; else above the nearest fly cell centre, at confirm_alt
        if the target stays in view there, else at survey altitude. Returns ((x, y, z), target_in_view)."""
        g, P = self.grid, self.p
        if g.safe_point(tx, ty):
            return (tx, ty, P.confirm_alt_m), True
        hx, hy = g.center(g.nearest_fly_cell(tx, ty))
        off = float(np.hypot(hx - tx, hy - ty))
        for alt in (P.confirm_alt_m, P.survey_alt_m):
            if off <= footprint_half_short_m(alt) - P.view_margin_m:
                return (hx, hy, alt), True
        return (hx, hy, P.survey_alt_m), False

    def trace_signals(self, t: float) -> dict:
        """Signals for the simulator trace (docs/research/05-formal.md): fault_det latch, orphans = search or
        confirm tasks still assigned to a declared-failed scout, orphan_age = seconds since the oldest such
        owner's heartbeat timeout, declared_failed_<scout>."""
        failed = [s for s in self.ids if self.hb.declared[s]]
        orphans, ages = 0, []
        for s in failed:
            n = int(s in self.search_tasks) + sum(1 for c in self.confirms.values() if c["scout"] == s and c["t_done"] is None)
            if n:
                orphans += n
                ages.append(t - self.hb.declared_at.get(s, t))
        sig = {"fault_det": 1 if self.hb.declared_at else 0, "orphans": orphans,
               "orphan_age": max(ages) if ages else 0.0}
        for s in self.ids:
            sig[f"declared_failed_{s}"] = 1 if self.hb.declared[s] else 0
        return sig

    def _check_complete(self, t: float) -> list:
        """Mission complete = full coverage in the coordinator's map, no open confirm task, and either no track
        left that needs a confirm (queue drained) or the post-coverage confirm window is over (bounded drain:
        perception keeps producing new TENTATIVE tracks from every look, so the queue alone need not empty)."""
        if self.mission_complete:
            return []
        ev = []
        if self.t_cov_done is None:
            if self.cov.uncovered().any():
                return []
            self.t_cov_done = t
            ev.append(Event(t=t, type="coverage_complete", actor="c", details={
                "coverage": round(self.cov.fraction(), 4), "n_confirm_issued": self.n_confirm}))
        if self.confirms:
            return ev
        left = sum(1 for tr in self.tags.tracks if self.tags.needs_confirm(tr, t + 1e6))
        if left and not self._drain_over(t):
            return ev
        self.mission_complete = True
        ev.append(Event(t=t, type="mission_complete", actor="c", details={
            "coverage": round(self.cov.fraction(), 4), "n_reported": len(self.victim_list()),
            "n_confirm_issued": self.n_confirm, "confirms_left_unissued": left,
            "end_rule": "drain_window" if left else "queue_drained"}))
        return ev

    # ------------------------------------------------------------------ outgoing + own motion
    def _outgoing(self, t: float) -> list:
        if t < self.next_send_t:
            return []
        self.next_send_t = t + self.p.task_resend_s
        out = []
        for s in self.hb.alive():
            st = self.search_tasks.get(s)
            if st is not None:
                out.append(Outbound(s, st))
            for c in self.confirms.values():
                if c["scout"] == s and c["t_done"] is None:
                    out.append(Outbound(s, c["task"]))
        return out

    def _own_velocity(self, own_pos, neighbours):
        pos = np.asarray(own_pos, float)
        self._vel = self._last_cmd                                   # velocity estimate: last command
        if not self._route_planned:
            self._route_planned = True
            self._route = plan_transit(self.grid, pos[:2], self.station_xy, self.p.coord_alt_m)
        if not self._airborne and pos[2] >= self.p.coord_alt_m - 1.0:
            self._airborne = True
        if not self._airborne:
            v_des = np.array([0.0, 0.0, self.p.climb_mps])                    # climb vertically at the pad first
        else:
            while self._route and np.linalg.norm(pos - np.asarray(self._route[0])) < self.p.arrive_m:
                self._route.pop(0)
            if self._route:
                nxt = self._route[1] if len(self._route) > 1 else None
                v_des = follow(pos, self._route[0], nxt, self.p.cruise_mps, self.p.accel_mps2, self.p.climb_mps, self.p.corner_r_m,
                           self._vel, self.p.vel_lag_s)
            else:
                tgt = np.array([*self.station_xy, self.p.coord_alt_m])
                v_des = follow(pos, tgt, None, self.p.cruise_mps, self.p.accel_mps2, self.p.climb_mps, self.p.corner_r_m,
                           self._vel, self.p.vel_lag_s) \
                    if np.linalg.norm(pos - tgt) > self.p.arrive_m else np.zeros(3)
        v, _ = _filter(self.p, v_des, neighbours, self.p.climb_mps, v_self=self._vel)   # own velocity: last command
        self._last_cmd = np.asarray(v, float)
        return v


# ====================================================================== scout
class ScoutController:
    """Scout-side policy: take off, follow search waypoints, run confirm detours, ack tasks, send
    telemetry (5 Hz heartbeat) and tags (repeated, buffered while the link is down), blackout behaviour
    (finish the current task, then HOLD_NO_LINK), CBF-filtered velocity. A killed scout lands."""

    def __init__(self, drone_id: str, grid: GridMap, params: CoordParams, start_xyz):
        self.id = drone_id
        self.grid = grid
        self.p = params
        self.start = tuple(float(v) for v in start_xyz)
        self.epoch = 0
        self.search: Optional[Task] = None
        self.search_idx = 0
        self.prefix: list = []                 # transit points before (re)joining the search path
        self.need_route = False
        self.resume_xy = None                  # where a confirm detour left the current sweep segment
        self.hold_xy = None                    # latched position-hold point while idle
        self.vel = np.zeros(3)
        self.last_pos = self.start
        self.confirm: Optional[Task] = None
        self.confirm_phase = None              # "go" | "descend" | "hover" | "climb"
        self.confirm_route: list = []
        self.hover_t0 = None
        self.last_confirm = None               # (task_id, t_hover_start, t_hover_end)
        self.done_ids: set = set()
        self.last_rx = -1e9
        self.link_ok = False
        self.tel_seq = 0
        self.next_tel_t = 0.0
        self.tagq: list = []                   # [{"tag": Tag, "sends": [t, ...]}]
        self.last_ack: dict = {}
        self.status = Status.TAKEOFF
        self.killed = False
        self.airborne = False

    def kill(self, t: float) -> None:
        """Fault injection hook: the scout stops talking and lands (team decision 2)."""
        self.killed = True
        self.status = Status.LANDING

    # ------------------------------------------------------------------ main tick
    def step(self, t: float, est_pos, est_vel, inbox=(), new_tags=(), neighbours=()) -> ControlOutput:
        pos = np.asarray(est_pos, float)
        if self.killed:
            if pos[2] <= 0.05:
                self.status = Status.LANDED
                return ControlOutput(velocity=(0.0, 0.0, 0.0), messages=[], status=self.status)
            return ControlOutput(velocity=(0.0, 0.0, -self.p.land_mps), messages=[], status=Status.LANDING)
        out: list = []
        self.last_pos = tuple(float(v) for v in pos)
        self.vel = np.asarray(est_vel, float)
        self._receive(t, inbox, out)
        was_ok = self.link_ok
        self.link_ok = (t - self.last_rx) <= self.p.link_timeout_s
        if was_ok and not self.link_ok:                   # sends just before the loss were probably lost
            cutoff = t - self.p.link_timeout_s - 0.5
            for q in self.tagq:
                q["sends"] = [s for s in q["sends"] if s <= cutoff]
        v_des = self._navigate(t, pos)
        v, _ = _filter(self.p, v_des, neighbours, self.p.climb_mps, v_self=self.vel)
        for g in new_tags:
            self.tagq.append({"tag": self._stamp(g), "sends": []})
        self._send_tags(t, out)
        if t >= self.next_tel_t:
            self.next_tel_t = max(self.next_tel_t + 1.0 / self.p.telemetry_hz, t)
            task_id, idx = self._progress()
            out.append(Outbound(COORD_ID, Telemetry(drone_id=self.id, t=t, seq=self.tel_seq, est_x=float(pos[0]),
                                                    est_y=float(pos[1]), est_z=float(pos[2]), vx=v[0], vy=v[1],
                                                    vz=v[2], status=self.status, task_id=task_id, path_index=idx)))
            self.tel_seq += 1
        return ControlOutput(velocity=v, messages=out, status=self.status)

    # ------------------------------------------------------------------ tasks
    def _receive(self, t, inbox, out):
        tasks = sorted((m for m in inbox if isinstance(m, Task) and m.assigned_scout == self.id),
                       key=lambda k: (k.epoch, k.issued_at, k.task_id))
        if any(True for m in inbox):
            self.last_rx = t
        for task in tasks:
            if task.epoch < self.epoch:
                continue                                       # older epoch: ignore
            if t - self.last_ack.get(task.task_id, -1e9) >= 1.0:
                self.last_ack[task.task_id] = t
                out.append(Outbound(COORD_ID, TaskAck(task_id=task.task_id, epoch=task.epoch, drone_id=self.id, t=t)))
            if task.task_id in self.done_ids:
                continue
            if task.epoch > self.epoch:
                self.epoch = task.epoch
                if self.search is not None and self.search.epoch < self.epoch:
                    self.search = None
                if self.confirm is not None and self.confirm.epoch < self.epoch:
                    self.confirm = None
                    self.confirm_phase = None
                    self.need_route = True
            if task.kind == "search":
                if self.search is None or self.search.task_id != task.task_id:
                    self.search = task
                    self.search_idx = 0
                    self.need_route = True
                    self.resume_xy = None
                    self.hold_xy = None
            elif task.kind == "confirm" and self.confirm is None:
                self.confirm = task
                self.confirm_phase = "go"
                self.confirm_route = []
                self.resume_xy = self._leave_point()
                self.hold_xy = None

    def _leave_point(self):
        """Point on the search segment being flown that is nearest to the scout, so the sweep resumes there
        after a detour (transiting straight to the segment's end would skip the rest of the lane)."""
        if self.search is None or self.prefix or not (0 < self.search_idx < len(self.search.waypoints)):
            return None
        a = np.asarray(self.search.waypoints[self.search_idx - 1][:2], float)
        b = np.asarray(self.search.waypoints[self.search_idx][:2], float)
        p = np.asarray(self.last_pos[:2], float)
        ab = b - a
        L2 = float(ab @ ab)
        s = 0.0 if L2 < 1e-9 else float(np.clip((p - a) @ ab / L2, 0.0, 1.0))
        return tuple(a + s * ab)

    def _progress(self):
        if self.confirm is not None:
            return self.confirm.task_id, 0
        if self.search is not None:
            return self.search.task_id, self.search_idx
        return None, 0

    def _stamp(self, g: Tag) -> Tag:
        """Mark a tag as the answer to a confirm task if its look overlaps the confirm hover."""
        if g.task_id is None and self.last_confirm is not None:
            tid, h0, h1 = self.last_confirm
            if g.t_last >= h0 - 0.5 and g.t_first <= (h1 if h1 is not None else g.t_last) + 0.5:
                return replace(g, task_id=tid)
        return g

    # ------------------------------------------------------------------ motion
    def _navigate(self, t, pos):
        P = self.p
        if not self.airborne:
            if pos[2] < P.survey_alt_m - 1.0:
                self.status = Status.TAKEOFF
                return np.array([0.0, 0.0, P.climb_mps])
            self.airborne = True
            self.need_route = True
        if self.confirm is not None:
            return self._confirm_motion(t, pos)
        if self.search is not None and self.search_idx < len(self.search.waypoints):
            wps = self.search.waypoints
            if self.need_route:
                self.need_route = False
                tgt = self.resume_xy if self.resume_xy is not None else wps[self.search_idx]
                self.resume_xy = None
                if np.linalg.norm(pos[:2] - np.asarray(tgt[:2])) > P.arrive_m:
                    self.prefix = plan_transit(self.grid, pos[:2], tgt[:2], P.survey_alt_m)
                else:
                    self.prefix = []
            while self.prefix and np.linalg.norm(pos - np.asarray(self.prefix[0])) < P.arrive_m:
                self.prefix.pop(0)
            if self.prefix:
                self.status = Status.TRANSIT
                nxt = self.prefix[1] if len(self.prefix) > 1 else wps[self.search_idx]
                return follow(pos, self.prefix[0], nxt, P.cruise_mps, P.accel_mps2, P.climb_mps, P.corner_r_m,
                          self.vel, P.vel_lag_s)
            while self.search_idx < len(wps) and np.linalg.norm(pos - np.asarray(wps[self.search_idx])) < P.arrive_m:
                self.search_idx += 1
            if self.search_idx < len(wps):
                self.status = Status.SWEEP
                nxt = wps[self.search_idx + 1] if self.search_idx + 1 < len(wps) else None
                return follow(pos, wps[self.search_idx], nxt, P.cruise_mps, P.accel_mps2, P.climb_mps, P.corner_r_m,
                          self.vel, P.vel_lag_s)
        # no task left: position hold at a latched point at survey altitude. A zero-velocity command is NOT a
        # hold: under wind gusts the drone random-walks (seen in the simulator: an idle scout drifted from a safe
        # hold point to 2.7 m from an NFZ in about 100 s), so hold a fixed point that respects the NFZ margin.
        self.status = Status.IDLE if self.link_ok else Status.HOLD_NO_LINK
        if self.hold_xy is None:
            x, y = float(pos[0]), float(pos[1])
            self.hold_xy = (x, y) if self.grid.safe_point(x, y) else self.grid.center(self.grid.nearest_fly_cell(x, y))
        hold = np.array([self.hold_xy[0], self.hold_xy[1], P.survey_alt_m])
        return follow(pos, hold, None, P.cruise_mps, P.accel_mps2, P.climb_mps, P.corner_r_m,
                          self.vel, P.vel_lag_s) \
            if np.linalg.norm(pos - hold) > 0.3 else np.zeros(3)

    def _confirm_motion(self, t, pos):
        P = self.p
        hover = np.asarray(self.confirm.waypoints[0], float)
        if self.confirm_phase == "go":
            if not self.confirm_route:
                self.confirm_route = plan_transit(self.grid, pos[:2], hover[:2], P.survey_alt_m) or \
                    [(hover[0], hover[1], P.survey_alt_m)]
                if np.hypot(*(np.asarray(self.confirm_route[-1][:2]) - hover[:2])) > 0.5:
                    self.confirm_route.append((hover[0], hover[1], P.survey_alt_m))
            while self.confirm_route and np.linalg.norm(pos - np.asarray(self.confirm_route[0])) < P.arrive_m:
                self.confirm_route.pop(0)
            if self.confirm_route:
                self.status = Status.TRANSIT
                nxt = self.confirm_route[1] if len(self.confirm_route) > 1 else None
                return follow(pos, self.confirm_route[0], nxt, P.cruise_mps, P.accel_mps2, P.climb_mps, P.corner_r_m,
                          self.vel, P.vel_lag_s)
            self.confirm_phase = "descend"
        self.status = Status.CONFIRM
        if self.confirm_phase == "descend":
            if np.linalg.norm(pos - hover) < P.arrive_m:
                self.confirm_phase = "hover"
                self.hover_t0 = t
                self.last_confirm = (self.confirm.task_id, t, None)
            else:
                return follow(pos, hover, None, P.cruise_mps, P.accel_mps2, P.climb_mps, P.corner_r_m,
                          self.vel, P.vel_lag_s)
        if self.confirm_phase == "hover":
            if t - self.hover_t0 < P.confirm_hover_s:
                return follow(pos, hover, None, P.cruise_mps, P.accel_mps2, P.climb_mps, P.corner_r_m,
                          self.vel, P.vel_lag_s) \
                    if np.linalg.norm(pos - hover) > 0.3 else np.zeros(3)
            self.confirm_phase = "climb"
            self.last_confirm = (self.confirm.task_id, self.hover_t0, t)
        top = np.array([hover[0], hover[1], P.survey_alt_m])
        if np.linalg.norm(pos - top) > P.arrive_m:
            return follow(pos, top, None, P.cruise_mps, P.accel_mps2, P.climb_mps, P.corner_r_m,
                          self.vel, P.vel_lag_s)
        self.done_ids.add(self.confirm.task_id)
        self.confirm = None
        self.confirm_phase = None
        self.need_route = True
        return self._navigate(t, pos)

    # ------------------------------------------------------------------ tags
    def _send_tags(self, t, out):
        if not self.link_ok:
            return
        keep = []
        for q in self.tagq:
            sends = q["sends"]
            if len(sends) < self.p.tag_copies and (not sends or t - sends[-1] >= self.p.tag_copy_period_s):
                sends.append(t)
                out.append(Outbound(COORD_ID, q["tag"]))
            # keep finished entries a little longer: if the link turns out to have been lost, the copies
            # sent in the last link_timeout are invalidated and resent when it returns
            if len(sends) < self.p.tag_copies or t - sends[-1] <= self.p.link_timeout_s + 1.0:
                keep.append(q)
        self.tagq = keep
