// node check_parity.mjs <site_dir> : replays each torch reference trace (noise off, scripted command and push) with sim.js + onnxruntime-node.
// Needs onnxruntime-node resolvable from the working directory. Prints max |state| and |request| errors per policy and PARITY PASS/FAIL.
import fs from "fs"; import path from "path"; import { createRequire } from "module";
const site = path.resolve(process.argv[2] || "."); const require = createRequire(path.join(process.cwd(), "x.js")); const ort = require("onnxruntime-node");
const { TaskSim } = await import(path.join(site, "sim.js"));
const man = JSON.parse(fs.readFileSync(path.join(site, "manifest.json"))); const ref = JSON.parse(fs.readFileSync(path.join(site, "parity_ref.json")));
let all = true;
for (const [label, R] of Object.entries(ref.traces)) {
  const pol = man.policies.find((p) => p.label === label); const sess = await ort.InferenceSession.create(path.join(site, pol.file));
  const sim = new TaskSim({ ...man.tasks[pol.task], realism: pol.realism }); sim.noise = 0; sim.reset(R.trace[0].s, R.realism_params); let es = 0, er = 0;
  for (let k = 0; k < R.trace.length; k++) {
    sim.v_ref = k >= R.vref_k ? R.vref : 0; sim.F = k >= R.F_k[0] && k < R.F_k[1] ? R.F : 0;
    const out = await sess.run({ obs: new ort.Tensor("float32", sim.obs(), [1, 6 * sim.m.hist]) }); const req = out.action.data[0] + (pol.residual ? sim.expert() : 0);
    R.trace[k].s.forEach((v, i) => { es = Math.max(es, Math.abs(v - sim.s[i])); }); er = Math.max(er, Math.abs(req - R.trace[k].req));
    sim.step(req);
  }
  const pass = es < 2e-3 && er < 2e-3; all = all && pass;
  console.log(JSON.stringify({ policy: label, task: pol.task, residual: pol.residual, steps: R.trace.length, max_state_err: es, max_request_err: er, pass }));
}
console.log(all ? "PARITY PASS" : "PARITY FAIL"); process.exit(all ? 0 : 1);
