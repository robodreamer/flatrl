// sim.js: JavaScript port of the flatrl toy tasks for one env (float64): the SAME physics, action chain and observations the policies trained on.
//   mode "balance" = task_wheeled_pendulum.WheeledPendulum, mode "swingup" = task_swingup.SwingUp. Keep in sync with those files.
// Shared by index.html (browser) and check_parity.mjs (node parity test against torch traces written by rl.py export).
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
export class TaskSim {
  constructor(T) {
    this.m = T; this.mode = T.mode; this.par = { mass: 1, com: 1, motor: 1, fric: 1 }; this.lat = 0; this.noise = 1; this.v_ref = 0;
    this.ctrl_dt = T.sim.dt * T.sim.decimation; this.reset();
  }
  randn() { let u = 0, v = 0; while (u === 0) u = Math.random(); while (v === 0) v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  defaultState() { return this.mode === "swingup" ? [0, Math.PI + 0.2 * (Math.random() - 0.5), 0, 0] : [0, 0, 0, 0]; }
  reset(s0, realismParams) {
    this.s = (s0 || this.defaultState()).slice(); this.x_ref = 0; this.F = 0; this.pushLeft = 0; this.prev_a = 0; this.t = 0; this.fell = false; this.upSteps = 0;
    this.abuf = new Array(this.m.max_lat + 1).fill(0);
    this.resetRealism(realismParams);
    this.measure(); const f = this.frame(); this.hist = Array.from({ length: this.m.hist }, () => f.slice());
  }
  resetRealism(params) {
    const cfg = this.m.realism;
    this.actuator = null;
    if (!cfg?.enabled) return;
    const p = params ?? Object.fromEntries(Object.entries(cfg.cal).map(([key, nominal]) => {
      const latency = key.endsWith("_latency_steps");
      const [lo, hi] = cfg.randomize ? cfg.dr[key] : (latency ? [0, 0] : [1, 1]);
      const base = key === "tau_0" && nominal === 0 ? this.m.act.tau_max * this.par.motor : nominal;
      return [key, latency ? base + lo + Math.floor(Math.random() * (hi - lo + 1)) : base * (lo + Math.random() * (hi - lo))];
    }));
    this.actuator = { p, gap: 0, deflection: 0, action: Array(p.action_latency_steps + 1).fill(0), sensor: [] };
  }
  realisticTorque(tau, qd, dt) {
    const a = this.actuator, p = a.p;
    const power = tau * qd;
    const factor = power > 0 && p.w_no_load > 0 ? Math.max(0, 1 - Math.abs(qd) / p.w_no_load) : (power < 0 ? p.regen_limit_scale : 1);
    const limit = p.tau_0 * factor;
    const motor = clamp(tau, -limit, limit);
    const drive = clamp(motor / (p.tau_0 > 0 ? p.tau_0 : 1), -1, 1);
    const gap = a.gap + dt * ((p.w_no_load || 1) * drive - qd);
    const half = p.backlash_half;
    a.gap = clamp(gap, -half, half);
    const engaged = half === 0 || gap * Math.sign(motor) >= half;
    const input = engaged ? motor : 0;
    if (p.compliance_k > 0) {
      a.deflection = (dt * input + p.compliance_d * a.deflection) / Math.max(1e-12, dt * p.compliance_k + p.compliance_d);
    }
    const transmitted = p.compliance_k > 0 ? p.compliance_k * a.deflection : input;
    const stribeck = Math.exp(-((qd / Math.max(p.v_stribeck, 1e-8)) ** 2));
    const friction = (p.tau_coulomb + p.tau_stiction * stribeck) * Math.tanh(qd / Math.max(p.v_smooth, 1e-8)) + p.b_viscous * qd;
    return transmitted - friction;
  }
  trueErr() {
    const [x, th, xd, thd] = this.s, c = this.m.obs.xerr_clip;
    return [Math.min(c, Math.max(-c, x - this.x_ref)), this.mode === "swingup" ? wrap(th) : th, xd - this.v_ref, thd];
  }
  measure() {
    const e = this.trueErr();
    this.meas = e.map((v, i) => v + this.m.noise_std[i] * this.noise * (this.noise > 0 ? this.randn() : 0));
    if (this.actuator) {
      const a = this.actuator;
      if (!a.sensor.length) a.sensor = Array(a.p.sensor_latency_steps + 1).fill(this.meas);
      a.sensor.unshift(this.meas); a.sensor.pop();
      this.meas = a.sensor[a.p.sensor_latency_steps];
    }
    return this.meas;
  }
  frame() {
    const m = this.meas;
    return this.mode === "swingup" ? [m[0], Math.sin(m[1]), Math.cos(m[1]), m[2], m[3], this.prev_a] : [...m, this.v_ref, this.prev_a];
  }
  obs() { const o = new Float32Array(6 * this.m.hist); this.hist.forEach((f, k) => f.forEach((v, j) => { o[6 * k + j] = v * this.m.obs_scale[j]; })); return o; }
  lqr(z) { const K = this.m.expert.K; let u = 0; for (let i = 0; i < 4; i++) u -= K[i] * z[i]; return Math.max(-1, Math.min(1, u / this.m.act.tau_max)); }
  expert() {
    const z = this.meas, E = this.m.expert;
    if (E.type !== "swingup") return this.lqr(z);
    const [x, th, xd, thd] = z; if (Math.abs(th) < E.catch) return this.lqr(z);
    const En = 0.5 * E.J * thd * thd + E.Mgl * (Math.cos(th) - 1), sens = -(E.m11 + E.Mlr * Math.cos(th));
    const pump = Math.max(-1, Math.min(1, -E.k_e * En)) * Math.sign(thd * sens);
    return Math.max(-1, Math.min(1, pump - E.k_x * x - E.k_v * xd));
  }
  upright() { const e = this.trueErr(), c = this.m.sim; return Math.cos(e[1]) > Math.cos(c.up_angle) && Math.abs(e[3]) < c.up_rate; }
  accel(s, tau, F) {
    const c = this.m.sim, p = this.par, [, th, xd, thd] = s;
    const M = c.M * p.mass, l = c.l * p.com, Ib = c.Ib * p.mass * p.com * p.com, cth = Math.cos(th), sth = Math.sin(th);
    const m11 = M + c.mw + c.Iw / (c.r * c.r), m12 = M * l * cth, m22 = Ib + M * l * l, tj = -c.b_j * (xd / c.r - thd);
    const f1 = tau / c.r + M * l * sth * thd * thd - c.b_x * p.fric * xd + F + tj / c.r;
    const f2 = -tau + M * c.g * l * sth + F * l * cth - tj, det = m11 * m22 - m12 * m12;
    return [(m22 * f1 - m12 * f2) / det, (m11 * f2 - m12 * f1) / det];
  }
  push(F, dur) { this.F = F; this.pushLeft = dur; }
  step(request) {
    const c = this.m.sim, A = this.m.act, clipped = Math.max(-1, Math.min(1, request));
    const filt = A.rate_limit >= 2 ? clipped : this.prev_a + Math.max(-A.rate_limit, Math.min(A.rate_limit, clipped - this.prev_a));
    this.abuf.unshift(filt); this.abuf.pop(); const delivered = this.abuf[this.lat];
    let tau = delivered * A.tau_max * this.par.motor;
    if (A.w_free > 0) { const lim = A.tau_max * this.par.motor * Math.max(0, Math.min(1, 1 - Math.abs(this.s[2] / c.r) / A.w_free)); tau = Math.max(-lim, Math.min(lim, tau)); }
    const preRealism = tau / A.tau_max, actuator = this.actuator;
    let delayed = tau;
    if (actuator) {
      actuator.action.unshift(tau); actuator.action.pop();
      delayed = actuator.action[actuator.p.action_latency_steps];
    }
    let s = this.s.slice();
    for (let k = 0; k < c.decimation; k++) {
      if (actuator) tau = this.realisticTorque(delayed, s[2] / c.r - s[3], c.dt);
      const [xdd, thdd] = this.accel(s, tau, this.F); const xd = s[2] + c.dt * xdd, thd = s[3] + c.dt * thdd;
      s = [s[0] + c.dt * xd, s[1] + c.dt * thd, xd, thd];
    }
    this.s = s;
    if (this.pushLeft > 0) { this.pushLeft -= this.ctrl_dt; if (this.pushLeft <= 1e-9) { this.F = 0; this.pushLeft = 0; } }
    this.x_ref += this.v_ref * this.ctrl_dt; this.t += 1;
    const fall = this.mode === "swingup" ? Math.abs(s[0]) > c.track : Math.abs(s[1]) > c.fall_angle; this.fell = this.fell || fall;
    const up = this.mode === "swingup" && this.upright(); this.upSteps = up ? this.upSteps + 1 : 0;
    this.prev_a = filt; this.measure(); this.hist.unshift(this.frame()); this.hist.pop();
    return { fall, up, tau, request, clipped, filtered: filt,
      delivered: actuator ? tau / A.tau_max : delivered, applied: actuator ? preRealism : tau / A.tau_max };
  }
}
