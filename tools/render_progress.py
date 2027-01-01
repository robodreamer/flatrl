"""Replay NablaEngine checkpoints and render the synced poses with MuJoCo EGL."""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

SEED = 123
# Segment stop times in seconds and commands (heading-frame vx, vy, world wz).
PHASES = (
    (2.0, "Stand", (0.0, 0.0, 0.0)),
    (4.0, "Forward", (0.5, 0.0, 0.0)),
    (6.5, "Fast forward", (0.8, 0.0, 0.0)),
    (8.5, "Lateral left", (0.0, 0.4, 0.0)),
    (11.0, "Yaw left", (0.0, 0.0, 0.8)),
)
FPS = 25
STILL_TIME = 5.6
WIDTH, HEIGHT = 1260, 878
TILE_W, SCENE_H = 400, 270
BG, CARD = "#101922", "#1b2935"
WHITE, MUTED, TEAL, CORAL = "#f3f7fa", "#b6c7d4", "#79e4d2", "#ffb098"
TILE_H = 368


def font_dir():
    """Prefer Matplotlib's bundled DejaVu fonts so rendering does not depend on a system font path."""
    candidates = []
    try:
        import matplotlib
        candidates.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf")
    except Exception:
        pass
    candidates.append(Path("/usr/share/fonts/truetype/dejavu"))
    for path in candidates:
        if (path / "DejaVuSans.ttf").is_file():
            return path
    return candidates[0] if candidates else Path(".")


def tile_origin(i):
    return 18 + i % 3 * 412, 117 + i // 3 * 379


def rollout(path, cfg, algo_name):
    import torch

    import algo_nablapo
    import algo_ppo
    import task_g1_velocity_nabla as task

    env = task.make_env(cfg, "cuda")
    algo = algo_nablapo if algo_name == "nablapo" else algo_ppo
    controller = algo.load(path, env, None, "cuda")
    phase_ends = [round(stop / task.DT) for stop, _, _ in PHASES]
    commands = torch.tensor([cmd for _, _, cmd in PHASES], device=env.device)
    stride = round(1 / (FPS * task.DT))
    assert abs(stride * task.DT * FPS - 1) < 1e-9
    phase = 0
    falls = []
    frames = []
    for step in range(phase_ends[-1]):
        if step == phase_ends[phase]:
            phase += 1
        if step == 0 or step == phase_ends[phase - 1]:
            env.cases = commands[phase:phase + 1]
            env.cmd = env.cases.clone()
            env.freq.fill_(1)
            env.phase = task.gait_phase(env.t, env.freq, env.offset, env.cmd)
            obs = env.observe()
        if step % stride == 0:
            robot = env.robot()
            yaw = torch.atan2(robot.R[0, 1, 0], robot.R[0, 0, 0])
            vx = yaw.cos() * robot.v[0, 0] + yaw.sin() * robot.v[0, 1]
            vy = -yaw.sin() * robot.v[0, 0] + yaw.cos() * robot.v[0, 1]
            wz = robot.R[0, 2] @ robot.w[0]
            sample = torch.cat((env.qpos[0], torch.stack((vx, vy, wz)))).cpu().numpy()
            frames.append((sample[:-3], sample[-3:], len(falls), falls[-1] if falls else None))
        obs, _, _, info = env.step(controller(obs, env))
        if info["fall"].item():
            falls.append((step + 1) * task.DT)
    print(f"{path.stem}: {len(frames)} frames, fall/reset times {falls}", flush=True)
    return frames


def render_frames(model, traces, metrics, iterations, title):
    import mujoco as mj
    from PIL import Image, ImageDraw, ImageFont

    fonts = font_dir()
    try:
        title_font = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 30)
        heading = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 21)
        label_font = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 17)
        mono = ImageFont.truetype(str(fonts / "DejaVuSansMono.ttf"), 16)
    except OSError:
        title_font = heading = label_font = mono = ImageFont.load_default()

    data, camera, opt = mj.MjData(model), mj.MjvCamera(), mj.MjvOption()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = 142, -12, 2.65
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    with mj.Renderer(model, height=SCENE_H, width=TILE_W) as renderer:
        for frame, samples in enumerate(zip(*traces, strict=True)):
            time = frame / FPS
            phase = next(i for i, (end, _, _) in enumerate(PHASES) if time < end)
            _, phase_label, command = PHASES[phase]
            canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
            draw = ImageDraw.Draw(canvas)
            draw.text((18, 10), title, font=title_font, fill=WHITE)
            draw.text((19, 50), f"{time:04.1f} / 11.0 s   •   {phase_label}   •   No DR   •   Seed {SEED}",
                      font=label_font, fill=TEAL)
            draw.text((WIDTH - 18, 30), "Velocity (vx, vy) m/s · yaw rate rad/s",
                      font=label_font, fill=MUTED, anchor="ra")
            phase_start = 0
            for i, (end, label, _) in enumerate(PHASES):
                x = 18 + round((WIDTH - 36) * phase_start / PHASES[-1][0])
                right = 18 + round((WIDTH - 36) * end / PHASES[-1][0]) - 4
                draw.rectangle((x, 79, right, 83), fill=TEAL if i == phase else "#405669")
                draw.text((x, 86), label, font=label_font, fill=WHITE if i == phase else MUTED)
                phase_start = end
            for i, (iteration, sample) in enumerate(zip(iterations, samples, strict=True)):
                qpos, velocity, falls, last_fall = sample
                row = metrics[iteration]
                median = row["median"]
                if median is None:
                    median_label = "Unavailable"
                elif median == 1000:
                    median_label = "∞"
                    if row["falls"] is not None:
                        median_label += f" ({row['falls']}/15 fell)"
                else:
                    median_label = f"{median:.4f} m/s"
                x, y = tile_origin(i)
                draw.rectangle((x, y, x + TILE_W - 1, y + TILE_H - 1), fill=CARD)
                draw.text((x + 11, y + 5), f"Iteration {iteration:04d}", font=heading, fill=WHITE)
                draw.text((x + TILE_W - 11, y + 10), f"{row['train_s']:.2f} s training",
                          font=label_font, fill=MUTED, anchor="ra")
                draw.text((x + 11, y + 33), f"No-DR median error   {median_label}",
                          font=label_font, fill=TEAL if median is not None and median < 1000 else CORAL)
                data.qpos[:] = qpos
                camera.lookat[:] = (qpos[0], qpos[1], 0.68)
                mj.mj_kinematics(model, data)
                mj.mj_comPos(model, data)
                mj.mj_camlight(model, data)
                renderer.update_scene(data, camera=camera, scene_option=opt)
                canvas.paste(Image.fromarray(renderer.render()), (x, y + 60))
                if falls:
                    recent = time - last_fall < 0.6
                    label = f"Fall at {last_fall:.2f} s · reset #{falls}" if recent else f"Fall resets: {falls}"
                    draw.rounded_rectangle((x + 8, y + 68, x + 227, y + 96), radius=4, fill=BG)
                    draw.text((x + 15, y + 72), label, font=label_font, fill=CORAL)
                for j, (name, values, color) in enumerate((
                    ("Command", command, TEAL), ("Measured", velocity, WHITE),
                )):
                    display = "   ".join(f"{v:+.2f}" for v in values)
                    draw.text((x + 11, y + 333 + 17 * j), f"{name:9}   {display}",
                              font=mono, fill=color)
            yield canvas


def render_grid(run, out, config, iterations, scene, title):
    import mujoco as mj
    import numpy as np
    import torch

    import task_g1_velocity_nabla as task
    from common import apply_overrides, flatten

    base = apply_overrides(task.Cfg(), flatten(config["task"]))
    cfg = replace(base, **task.CONDITIONS["grid_nodr"], num_envs=1, seed=SEED,
                  eval_cmds=False, penalty_scale=1.0, reset_noise=False)
    field = "eval/grid_nodr/median_lin_err"
    metrics = {}
    with (run / "metrics.jsonl").open() as log:
        for row in map(json.loads, log):
            it = row["step"]
            if it in iterations and "train_s" in row:
                previous = metrics.get(it, {})
                metrics[it] = {"train_s": row["train_s"], "median": row.get(field, previous.get("median")),
                               "falls": row.get("eval/grid_nodr/falls", previous.get("falls"))}
    model = task.engine()["m"]
    if scene is not None:
        render_model = mj.MjModel.from_xml_path(str(scene))
        assert tuple(render_model.joint(i).name for i in range(render_model.njnt)) == tuple(
            model.joint(i).name for i in range(model.njnt))
        for name in ("jnt_qposadr", "jnt_pos", "jnt_axis", "body_pos", "body_quat"):
            np.testing.assert_allclose(getattr(render_model, name), getattr(model, name))
        model = render_model
    with torch.no_grad():
        traces = [rollout(run / "ckpt" / f"it_{it:04d}.pt", cfg, config["algo_name"]) for it in iterations]
    still_frame = round(STILL_TIME * FPS)
    frames = render_frames(model, traces, metrics, iterations, title)
    video = out / "progress.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-threads", "2",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for index, frame in enumerate(frames):
            if index == still_frame:
                frame.save(out / "progress_grid.png")
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg encoding failed")


def log_media(wb, out, iterations):
    import wandb

    out = Path(out)
    media = {"progress/grid_video": wandb.Video(str(out / "progress.mp4"), format="mp4",
                                               caption="Synchronized no-DR checkpoint rollouts")}
    for it in iterations:
        stem = f"it_{it:04d}"
        media[f"progress/{stem}"] = wandb.Video(str(out / f"{stem}.mp4"), format="mp4", caption=f"Checkpoint {it}")
    media["progress/grid_still"] = wandb.Image(str(out / "progress_grid.png"), caption=f"Checkpoint grid at {STILL_TIME:.2f} s")
    wb.log(media)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="local run directory")
    parser.add_argument("scene", type=Path, nargs="?", help="optional MJCF scene (defaults to the packaged engine model)")
    parser.add_argument("--out", type=Path, help="output directory (defaults to RUN/render/progress)")
    parser.add_argument("--iterations", type=int, nargs="+", help="up to six checkpoint iterations in grid order")
    parser.add_argument("--title", default="G1 velocity · NablaEngine", help="heading displayed on the grid")
    parser.add_argument("--reuse", action="store_true", help="use the grid MP4 and PNG already in --out (requires --iterations)")
    parser.add_argument("--wandb", metavar="RUN_ID", help="resume this W&B run and upload the progress media")
    args = parser.parse_args()
    run = args.run.resolve()
    out = args.out or run / "render" / "progress"
    if args.reuse and args.iterations is None:
        parser.error("--reuse requires --iterations in the existing grid's tile order")
    config = json.loads((run / "config.json").read_text())
    if config.get("task_name") != "g1_velocity_nabla" or config.get("algo_name") not in ("nablapo", "ppo"):
        parser.error("expected a g1_velocity_nabla run trained with nablapo or ppo")
    available = sorted(int(p.stem[3:]) for p in (run / "ckpt").glob("it_*.pt"))
    iterations = args.iterations
    if iterations is None:
        count = len(available)
        iterations = [available[round(i * (count - 1) / 5)] for i in range(6)] if count > 6 else available
    if not 1 <= len(iterations) <= 6 or len(set(iterations)) != len(iterations) or set(iterations) - set(available):
        parser.error("choose one to six distinct saved checkpoint iterations")
    out.mkdir(parents=True, exist_ok=True)
    video = out / "progress.mp4"
    if args.reuse:
        if not video.is_file() or not (out / "progress_grid.png").is_file():
            parser.error("--reuse requires progress.mp4 and progress_grid.png in the output directory")
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")
        render_grid(run, out, config, iterations, args.scene, args.title)
    for i, it in enumerate(iterations):
        x, y = tile_origin(i)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
                        "-vf", f"crop={TILE_W}:{TILE_H}:{x}:{y}:exact=1", "-an", "-c:v", "libx264",
                        "-threads", "2", "-movflags", "+faststart", str(out / f"it_{it:04d}.mp4")], check=True)
    (out / "iterations.json").write_text(json.dumps(iterations) + "\n")
    print(f"Progress media: {out}")
    if args.wandb:
        import wandb

        from common import wandb_key_from_file

        wandb_key_from_file()
        saved = json.loads((run / "results.json").read_text()).get("wandb", {})
        with wandb.init(id=args.wandb, resume="allow", project=saved.get("project", "flatrl"),
                        entity=saved.get("entity"), dir=str(run)) as wb:
            log_media(wb, out, iterations)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
